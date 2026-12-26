"""
Semantic validation: do two labels name the same kind of thing?
"""

from typing import Optional

from src.core.embeddings import Encoder, get_encoder
from src.core.labels import SYNONYMS, base_label
from .refinement_config import SEMANTIC_SIMILARITY_THRESHOLD


class SemanticValidator:
    """Finds labels such as "man" and "person" that may be one object detected twice."""

    def __init__(self, encoder: Optional[Encoder] = None):
        self._encoder = encoder

    def get_similarity(self, label1: str, label2: str) -> float:
        a, b = base_label(label1).lower(), base_label(label2).lower()
        if a == b or b in SYNONYMS.get(a, []) or a in SYNONYMS.get(b, []):
            return 1.0
        encoder = self._encoder or get_encoder()
        if encoder is None:
            return 0.0
        va, vb = encoder([a, b])
        return float(va @ vb)

    def is_redundant(self, subject: str, obj: str) -> bool:
        return self.get_similarity(subject, obj) > SEMANTIC_SIMILARITY_THRESHOLD
