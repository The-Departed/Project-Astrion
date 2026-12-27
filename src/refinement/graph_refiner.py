"""
Main Graph Refiner module.
Orchestrates the various refinement validators.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from src.core.cskg_client import CSKGClient
from .predicate_validator import PredicateValidator
from .refinement_config import CONFIDENCE_THRESHOLD, UNSUPPORTED_ACTION_PENALTY, Mode
from .semantic_validator import SemanticValidator
from .spatial_validator import SpatialValidator

LOGGER = logging.getLogger(__name__)


class GraphRefiner:
    """Removes duplicate, contradictory and implausible triplets."""

    def __init__(self, use_knowledge: bool = True, client: Optional[CSKGClient] = None):
        self.spatial = SpatialValidator()
        self.semantic = SemanticValidator()
        self.predicate_val = PredicateValidator(client) if use_knowledge else None

    def _duplicate_detections(self, triplets: List[Dict[str, Any]]) -> Dict[str, str]:
        """{name: reason} for objects that are a second detection of another object."""
        scores: Dict[str, float] = {}
        for t in triplets:
            for name in (t["subject"], t["object"]):
                scores[name] = max(scores.get(name, 0.0), t.get("confidence", 0.0))
        duplicates: Dict[str, str] = {}
        for t in triplets:
            sub, obj = t["subject"], t["object"]
            if sub in duplicates or obj in duplicates or sub == obj:
                continue
            if (self.spatial.is_redundant(t["bbox_subject"], t["bbox_object"])
                    and self.semantic.is_redundant(sub, obj)):
                keep, drop = sorted((sub, obj), key=lambda n: (-scores[n], n))
                duplicates[drop] = f"{drop} is a duplicate detection of {keep}"
        return duplicates

    def _problem(self, t: Dict[str, Any], duplicates: Dict[str, str]) -> Optional[str]:
        sub, predicate, obj = t["subject"], t["predicate"], t["object"]
        if t.get("confidence", 0.0) < CONFIDENCE_THRESHOLD:
            return f"Low confidence ({t.get('confidence', 0.0):.2f} < {CONFIDENCE_THRESHOLD})"
        for name in (sub, obj):
            if name in duplicates:
                return duplicates[name]
        if predicate == "exists_in":
            return None
        if Mode["USE_SPATIAL"] and not self.spatial.validate_spatial_relation(
                predicate, t.get("bbox_subject"), t.get("bbox_object")):
            return f"The boxes contradict '{predicate}'"
        if Mode["USE_KNOWLEDGE"] and self.predicate_val:
            verdict = self.predicate_val.check(sub, predicate, obj)
            if not verdict.plausible:
                return f"Implausible: {verdict.reason}"
            if verdict.supported is not None:
                t["cskg_support"] = verdict.supported
                if not verdict.supported:
                    t["confidence"] *= UNSUPPORTED_ACTION_PENALTY
        return None

    def refine(self, triplets: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Returns (kept, dropped). Dropped triplets carry a "reason"."""
        duplicates = self._duplicate_detections(
            [t for t in triplets if t["predicate"] != "exists_in"]) if Mode["USE_SEMANTIC"] else {}
        refined, dropped = [], []
        for triplet in triplets:
            triplet = dict(triplet)
            reason = self._problem(triplet, duplicates)
            if reason:
                dropped.append({**triplet, "reason": reason})
            else:
                refined.append(triplet)

        # Never lose an object just because all of its relations were dropped.
        present = {n for t in refined for n in (t["subject"], t["object"])}
        for t in dropped:
            for role in ("subject", "object"):
                name = t[role]
                if name in present or name in duplicates or name == "scene" \
                        or t.get("confidence", 0.0) < CONFIDENCE_THRESHOLD:
                    continue
                present.add(name)
                refined.append({"subject": name, "predicate": "exists_in", "object": "scene",
                                "bbox_subject": t[f"bbox_{role}"], "bbox_object": [0.0] * 4,
                                "confidence": t["confidence"]})
        LOGGER.info("Refinement: %d kept, %d dropped", len(refined), len(dropped))
        return refined, dropped

    def shutdown(self):
        if self.predicate_val:
            self.predicate_val.close()
