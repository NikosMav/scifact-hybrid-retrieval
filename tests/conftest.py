"""Shared fixtures for evidence_retrieval unit tests.

No MiniLM / sentence-transformers downloads.
"""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.preprocessing import normalize


def _stable_token_bucket(token: str, dim: int) -> int:
    """Process-independent bucket index (avoids PYTHONHASHSEED flake)."""
    digest = hashlib.md5(token.encode("utf-8"), usedforsecurity=False).digest()
    return int.from_bytes(digest[:4], "little") % dim


class FakeDenseEncoder:
    """Deterministic bag-of-words hash embeddings — no torch / MiniLM."""

    def __init__(self, model_name: str = "fake-minilm", batch_size: int = 64, dim: int = 16):
        self.model_name = model_name
        self.batch_size = batch_size
        self.dim = dim

    def encode(self, texts, show_progress: bool = False) -> np.ndarray:
        vectors = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for token in str(text).lower().split():
                vec[_stable_token_bucket(token, self.dim)] += 1.0
            vectors.append(vec)
        arr = np.vstack(vectors)
        # Avoid zero rows for empty strings.
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        return normalize(arr / norms, norm="l2").astype(np.float32)
