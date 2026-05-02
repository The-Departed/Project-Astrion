"""
Main Graph Refiner module.
Orchestrates the various refinement validators.
"""

from typing import List, Dict, Any, Tuple
from .refinement_config import CONFIDENCE_THRESHOLD, Mode
from .spatial_validator import SpatialValidator
from .semantic_validator import SemanticValidator
from .predicate_validator import PredicateValidator

class GraphRefiner:
    """
    Refines a scene graph by filtering out invalid or redundant triplets.
    """
    
    def __init__(self, use_knowledge: bool = True):
        self.spatial = SpatialValidator()
        self.semantic = SemanticValidator()
        self.predicate_val = PredicateValidator() if use_knowledge else None
        
    def refine(self, triplets: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Refines a list of triplets.
        Returns (refined_triplets, dropped_triplets).
        """
        refined = []
        dropped = []
        
        print(f"Refining {len(triplets)} triplets...")
        
        for tri in triplets:
            subject = tri.get("subject")
            predicate = tri.get("predicate")
            obj = tri.get("object")
            confidence = tri.get("confidence", 0.0)
            bbox_s = tri.get("bbox_subject")
            bbox_o = tri.get("bbox_object")
            
            # 1. Confidence Filter
            if confidence < CONFIDENCE_THRESHOLD:
                tri["reason"] = f"Low confidence ({confidence:.2f} < {CONFIDENCE_THRESHOLD})"
                dropped.append(tri)
                continue
            
            # 2. Semantic Redundancy Check
            if Mode["USE_SEMANTIC"] and self.semantic.is_redundant(subject, obj):
                # If they are semantically identical (e.g. "man" on "person") 
                # AND spatially overlapping, it's likely a duplicate detection
                if self.spatial.is_redundant(bbox_s, bbox_o):
                    tri["reason"] = f"Semantic and spatial redundancy (Subject: {subject}, Object: {obj})"
                    dropped.append(tri)
                    continue
            
            # 3. Spatial Validation
            if Mode["USE_SPATIAL"]:
                if not self.spatial.validate_spatial_relation(predicate, bbox_s, bbox_o):
                    tri["reason"] = f"Invalid spatial relation '{predicate}' for given bboxes"
                    dropped.append(tri)
                    continue

            # 4. Predicate Plausibility & Auto-Morphing (Knowledge Graph)
            if Mode["USE_KNOWLEDGE"] and self.predicate_val:
                is_valid, new_pred = self.predicate_val.validate_and_morph(subject, predicate, obj)
                if not is_valid:
                    # We mathematically drop this edge if it violates CSKG rules and cannot be morphed
                    tri["reason"] = f"Plausibility check failed using CSKG for ({subject}, {predicate}, {obj})"
                    dropped.append(tri)
                    continue
                else:
                    # Securely assign the morphed relation back into the graph
                    tri["predicate"] = new_pred
            
            # If all checks pass
            refined.append(tri)
            
        print(f"✓ Refinement complete. {len(refined)} kept, {len(dropped)} dropped.")
        return refined, dropped

    def shutdown(self):
        if self.predicate_val:
            self.predicate_val.close()
