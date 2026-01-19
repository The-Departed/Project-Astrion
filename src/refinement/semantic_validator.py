"""
Semantic validation for triplets using CSKG embeddings.
"""

import numpy as np
from typing import Optional
from sentence_transformers import SentenceTransformer, util
from .refinement_config import SEMANTIC_SIMILARITY_THRESHOLD

class SemanticValidator:
    """
    Validates labels using semantic embeddings to find redundancies or invalid maps.
    """
    
    def __init__(self, model_name: str = 'all-mpnet-base-v2'):
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        
    def get_similarity(self, label1: str, label2: str) -> float:
        """
        Calculates cosine similarity between two text labels.
        """
        # Ensure labels are strings
        label1 = str(label1)
        label2 = str(label2)
        
        # Lowercase and strip for basic normalization
        embeddings = self.model.encode([label1.lower().strip(), label2.lower().strip()], convert_to_tensor=True)
        cosine_score = util.cos_sim(embeddings[0], embeddings[1])
        return float(cosine_score)

    def is_redundant(self, subject: str, obj: str) -> bool:
        """
        If subject and object are semantically nearly identical, they might be redundant.
        Example: "man" and "person" in the same spatial location.
        """
        similarity = self.get_similarity(subject, obj)
        return similarity > SEMANTIC_SIMILARITY_THRESHOLD
