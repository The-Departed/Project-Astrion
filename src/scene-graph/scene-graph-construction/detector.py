"""Detector wrapper for YOLO outputs.
Loads the trained YOLO model dynamically and runs inference to produce detections
with labels, bounding boxes, and confidence scores.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch
from ultralytics import YOLO

LOGGER = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single object detection."""
    label: str
    bbox: List[float]  # [x1, y1, x2, y2]
    score: float


WEIGHTS_ROOT = Path(__file__).resolve().parent.parent / "yolo" / "yolo_results"
FALLBACK_WEIGHTS = "yolo26n.pt"  # official COCO weights; ultralytics downloads them on first use


def trained_weights(variant: str = "after") -> Path:
    """Path of the project's own weights: ``after`` or ``before`` augmentation."""
    return WEIGHTS_ROOT / f"yolo26n_{variant}_augmentation" / "weights" / "best.pt"


def resolve_weights(weights_path: Optional[str] = None) -> str:
    """The requested weights, else the project's best weights, else the official ones."""
    if weights_path:
        if not Path(weights_path).exists():
            raise FileNotFoundError(f"YOLO weights not found at {weights_path}")
        return str(weights_path)
    for variant in ("after", "before"):
        if trained_weights(variant).exists():
            return str(trained_weights(variant))
    LOGGER.warning("No trained YOLO weights under %s; using the official %s instead.",
                   WEIGHTS_ROOT, FALLBACK_WEIGHTS)
    return FALLBACK_WEIGHTS


class YoloDetector:
    """Runs YOLO inference and returns filtered detections."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        score_threshold: float = 0.2,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.score_threshold = score_threshold
        
        self.weights = resolve_weights(weights_path)
        LOGGER.info(f"Loading YOLO model from {self.weights} on {self.device}")
        self.model = YOLO(self.weights)

    def predict(self, image_path, score_threshold: Optional[float] = None) -> List[Detection]:
        threshold = score_threshold if score_threshold is not None else self.score_threshold
        
        results = self.model.predict(
            source=image_path,
            device=self.device,
            conf=threshold,
            verbose=False
        )
        
        detections: List[Detection] = []
        if not results:
            return detections
            
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections
            
        for box in boxes:
            score = float(box.conf.item())
            if score < threshold:
                continue
                
            class_id = int(box.cls.item())
            class_name = result.names.get(class_id, f"Unknown ({class_id})")
            
            # Convert to [x1, y1, x2, y2]
            xyxy = box.xyxy[0].tolist()
            
            detections.append(
                Detection(
                    label=class_name,
                    bbox=xyxy,
                    score=score,
                )
            )
            
        return detections


__all__ = ["YoloDetector", "Detection", "trained_weights", "resolve_weights"]
