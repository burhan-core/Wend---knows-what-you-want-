"""The shared cross-domain semantic space (ADR-0004).

One sentence-transformer embeds every item in every domain, which is the single
decision that makes cross-domain influence possible at all: a shift driven by
music lands in the same coordinates films are retrieved from. Without it you
would need a hand-built mapping between domains, and the product's core claim
would be a hardcoded rule rather than an emergent property.

`all-mpnet-base-v2` runs locally: no per-request cost and no rate limit on a
batch job that touches every catalog item (ARCHITECTURE.md).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol, runtime_checkable

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_DIM = 768


@runtime_checkable
class Encoder(Protocol):
    """What the rest of the system is allowed to assume about the model.

    Narrow on purpose: everything downstream depends on this, not on
    sentence-transformers, so tests can substitute a deterministic encoder and
    the model can be swapped without touching retrieval or ranking.
    """

    @property
    def dimension(self) -> int: ...

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEncoder:
    """The real encoder. Loading is deferred to first use, not import.

    Importing this module must stay cheap: `app.main` imports it transitively,
    and a ~420MB model load at import time would put a cold start into every
    test collection and every `--reload` cycle.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self._model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        # normalize_embeddings=True so cosine similarity is a plain dot product
        # and vectors from different batches stay directly comparable. Qdrant is
        # configured for cosine distance to match (see db/vector_store.py).
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]


@lru_cache(maxsize=1)
def get_encoder() -> Encoder:
    """One process-wide encoder. The model is several hundred MB resident."""
    return SentenceTransformerEncoder()
