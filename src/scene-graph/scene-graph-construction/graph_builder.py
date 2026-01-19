"""Scene graph construction: pair objects and build triplets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

from detector import Detection
from relation_infer import infer_predicate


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


def build_triplets(detections: List[Detection]) -> List[Triplet]:
    triplets: List[Triplet] = []
    for i, det_sub in enumerate(detections):
        for j, det_obj in enumerate(detections):
            if i == j:
                continue
            predicate = infer_predicate(tuple(det_sub.bbox), tuple(det_obj.bbox))
            confidence = min(det_sub.score, det_obj.score)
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


def save_triplets(triplets: List[Triplet], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = [t.to_dict() for t in triplets]
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


__all__ = ["Triplet", "build_triplets", "save_triplets"]
