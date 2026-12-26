"""One shared, lazily loaded sentence-embedding model (loading it is slow)."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Callable, Optional, Sequence

import numpy as np

LOGGER = logging.getLogger(__name__)
MODEL_NAME = "all-mpnet-base-v2"

Encoder = Callable[[Sequence[str]], np.ndarray]


@lru_cache(maxsize=1)
def get_encoder() -> Optional[Encoder]:
    """Returns texts -> unit vectors, or None when the model cannot be loaded."""
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME)
    except Exception as error:  # missing package, or no network on first download
        LOGGER.warning("Sentence embeddings are unavailable (%s).", error)
        return None

    @lru_cache(maxsize=20000)
    def encode_one(text: str) -> np.ndarray:
        return model.encode(text, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

    return lambda texts: np.stack([encode_one(t) for t in texts])
