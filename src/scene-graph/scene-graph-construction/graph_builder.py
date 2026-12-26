"""Scene graph construction: pair objects and build triplets using neural relations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from detector import Detection


@dataclass
class Triplet:
    """Scene graph triplet."""

    subject: str
    predicate: str
    object: str
    bbox_subject: List[float]
    bbox_object: List[float]
    confidence: float

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "bbox_subject": self.bbox_subject,
            "bbox_object": self.bbox_object,
            "confidence": self.confidence,
        }


def build_triplets(
    detections: List[Detection],
    relations: List[Tuple[int, int, str, float]],
) -> List[Triplet]:
    """Combines detections and neural relations into Triplets.

    relations is a list of (sub_idx, obj_idx, predicate, predicate_score).
    confidence is computed as min(det_sub.score, det_obj.score) * predicate_score.
    """
    triplets: List[Triplet] = []
    
    for sub_idx, obj_idx, predicate, pred_score in relations:
        det_sub = detections[sub_idx]
        det_obj = detections[obj_idx]
        
        # Neural confidence computation
        confidence = min(det_sub.score, det_obj.score) * pred_score
        
        triplets.append(
            Triplet(
                subject=det_sub.label,
                predicate=predicate,
                object=det_obj.label,
                bbox_subject=det_sub.bbox,
                bbox_object=det_obj.bbox,
                confidence=confidence,
            )
        )
        
    return triplets


def isolated_triplets(detections: List[Detection]) -> List[Triplet]:
    """Keeps objects that take part in no relation visible in the graph."""
    return [Triplet(d.label, "exists_in", "scene", d.bbox, [0.0, 0.0, 0.0, 0.0], d.score) for d in detections]


def save_triplets(triplets: List[Triplet], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = [t.to_dict() for t in triplets]
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


__all__ = ["Triplet", "build_triplets", "isolated_triplets", "save_triplets"]
