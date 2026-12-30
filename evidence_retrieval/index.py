"""Rank passages with BM25, a dense encoder, or both fused."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from evidence_retrieval.encoders import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_DENSE_MODEL,
    BM25Encoder,
    DenseEncoder,
)

Method = Literal["bm25", "dense", "hybrid"]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[tuple[int, float]]],
    k_rrf: int = 60,
    fetch: int | None = None,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked (index, score) lists with Reciprocal Rank Fusion.

    Only ranks matter; input scores are ignored. The chat and the benchmark
    both use this function.
    """
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (idx, _) in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    if fetch is not None:
        ordered = ordered[:fetch]
    return [(int(i), float(s)) for i, s in ordered]


@dataclass
class IndexConfig:
    dense_model: str = DEFAULT_DENSE_MODEL
    embed_batch_size: int = 64
    bm25_k1: float = DEFAULT_BM25_K1
    bm25_b: float = DEFAULT_BM25_B

    def __post_init__(self) -> None:
        if self.embed_batch_size < 1:
            raise ValueError("embed_batch_size must be >= 1")
        if self.bm25_k1 <= 0:
            raise ValueError("bm25_k1 must be > 0")
        if not 0 <= self.bm25_b <= 1:
            raise ValueError("bm25_b must be between 0 and 1")


@dataclass
class Hit:
    rank: int
    score: float
    chunk_id: str
    title: str
    passage: str
    method: str


class PassageIndex:
    """In-memory BM25 and dense index over a table of passages."""

    def __init__(
        self,
        chunks: pd.DataFrame,
        bm25: BM25Encoder,
        dense_embeddings: np.ndarray,
        dense_encoder: DenseEncoder,
    ):
        self.chunks = chunks
        self.bm25 = bm25
        self.dense_embeddings = dense_embeddings
        self.dense_encoder = dense_encoder
        # Brute-force cosine. Exact search is enough at this size.
        self._dense_nn = NearestNeighbors(
            n_neighbors=min(1000, len(chunks)), metric="cosine", algorithm="brute"
        ).fit(dense_embeddings)

    @classmethod
    def from_passages(
        cls,
        passages: pd.DataFrame,
        config: IndexConfig | None = None,
        dense_encoder: DenseEncoder | None = None,
        show_progress: bool = False,
    ) -> "PassageIndex":
        """Index a table with ``chunk_id`` and ``passage`` columns, and optionally ``title``."""
        if "passage" not in passages.columns or "chunk_id" not in passages.columns:
            raise ValueError("passages must include chunk_id and passage columns")
        config = config or IndexConfig()
        chunks = passages.copy().reset_index(drop=True)
        chunks["chunk_id"] = chunks["chunk_id"].astype(str)
        chunks["passage"] = chunks["passage"].astype(str)
        if "title" not in chunks.columns:
            chunks["title"] = chunks["chunk_id"]

        texts = chunks["passage"].tolist()
        bm25 = BM25Encoder(k1=config.bm25_k1, b=config.bm25_b).fit(texts, show_progress=show_progress)
        if dense_encoder is None:
            dense_encoder = DenseEncoder(
                model_name=config.dense_model, batch_size=config.embed_batch_size
            )
        return cls(chunks, bm25, dense_encoder.encode(texts, show_progress=show_progress), dense_encoder)

    def query(self, text: str, top_k: int = 5, method: Method = "hybrid") -> list[Hit]:
        text = (text or "").strip()
        if not text:
            raise ValueError("query text must be non-empty")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        # Fusion looks deeper than the number of results returned.
        fetch = min(len(self.chunks), max(top_k * 15, top_k + 30))
        if method == "bm25":
            ranked = self.bm25.rank(text, fetch)
        elif method == "dense":
            ranked = self._rank_dense(text, fetch)
        elif method == "hybrid":
            ranked = reciprocal_rank_fusion(
                [self.bm25.rank(text, fetch), self._rank_dense(text, fetch)], fetch=fetch
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        hits = []
        for rank, (position, score) in enumerate(ranked[:top_k], start=1):
            row = self.chunks.iloc[position]
            hits.append(Hit(rank, float(score), row["chunk_id"], str(row["title"]), row["passage"], method))
        return hits

    def _rank_dense(self, text: str, fetch: int) -> list[tuple[int, float]]:
        distances, indices = self._dense_nn.kneighbors(
            self.dense_encoder.encode([text]), n_neighbors=fetch
        )
        return [(int(i), float(1.0 - d)) for d, i in zip(distances[0], indices[0])]
