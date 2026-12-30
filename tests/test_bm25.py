"""BM25 encoder and index path. No BEIR download and no torch."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from evidence_retrieval.encoders import BM25Encoder
from evidence_retrieval.index import IndexConfig, PassageIndex
from tests.conftest import FakeDenseEncoder


def test_bm25_ranks_the_matching_document_first():
    corpus = [
        "school lunch menu vegetables allergy labeling cafeteria",
        "federal reserve raised interest rates amid persistent inflation",
        "local park concert schedule and outdoor seating",
    ]
    encoder = BM25Encoder().fit(corpus, show_progress=False)
    ranked = encoder.rank("interest rates and inflation", fetch=3)
    assert ranked[0][0] == 1
    assert ranked[0][1] > ranked[1][1]


def test_bm25_save_load_roundtrip(tmp_path: Path):
    corpus = [
        "mitochondria produce ATP in eukaryotic cells",
        "glaciers retreat when summer temperatures rise",
    ]
    encoder = BM25Encoder().fit(corpus, show_progress=False)
    encoder.save(tmp_path / "bm25")
    loaded = BM25Encoder.load(tmp_path / "bm25")
    original = encoder.rank("mitochondria ATP", fetch=2)
    restored = loaded.rank("mitochondria ATP", fetch=2)
    assert [idx for idx, _ in restored] == [idx for idx, _ in original]
    assert restored[0][0] == 0


def _index() -> PassageIndex:
    passages = pd.DataFrame(
        [
            {"chunk_id": 1, "title": "Rates", "passage": "the federal reserve raised interest rates to fight inflation"},
            {"chunk_id": 2, "title": "Lunch", "passage": "the school board approved a lunch menu with more vegetables"},
            {"chunk_id": 3, "title": "Shares", "passage": "tech shares climbed after inflation data cooled interest rate fears"},
        ]
    )
    return PassageIndex.from_passages(passages, dense_encoder=FakeDenseEncoder())


def test_index_ranks_with_each_method():
    index = _index()
    hits = index.query("federal reserve interest rates", top_k=2, method="bm25")
    assert [h.rank for h in hits] == [1, 2]
    assert (hits[0].chunk_id, hits[0].title, hits[0].method) == ("1", "Rates", "bm25")
    assert index.query("lunch menu vegetables", top_k=1, method="dense")[0].chunk_id == "2"
    hybrid = index.query("federal reserve interest rates", top_k=2)
    assert hybrid[0].method == "hybrid"
    assert hybrid[0].chunk_id in {"1", "3"}


def test_index_rejects_bad_queries():
    index = _index()
    for kwargs in ({"text": " "}, {"text": "rates", "top_k": 0}, {"text": "rates", "method": "tfidf"}):
        with pytest.raises(ValueError):
            index.query(**kwargs)
    with pytest.raises(ValueError, match="chunk_id"):
        PassageIndex.from_passages(pd.DataFrame({"passage": ["a"]}), dense_encoder=FakeDenseEncoder())


@pytest.mark.parametrize("kwargs", [{"embed_batch_size": 0}, {"bm25_k1": 0}, {"bm25_b": 1.5}])
def test_index_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        IndexConfig(**kwargs)
