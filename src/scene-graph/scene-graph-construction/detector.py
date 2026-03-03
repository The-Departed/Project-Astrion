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


def _find_yolo_weights() -> Path:
    """Dynamically find the first YOLO .pt or .onnx model in the yolo/yolo26n_before_augmentation/weights directory."""
    yolo_models_dir = Path(__file__).resolve().parent.parent / "yolo" / "yolo26n_before_augmentation" / "weights"
    
    if not yolo_models_dir.exists():
        yolo_models_dir.mkdir(parents=True, exist_ok=True)
        # We will assume a file will be placed here or downloaded if missing in real env
        # but the prompt restricts downloading. We must assume a file exists or will exist.
    
    candidates = list(yolo_models_dir.glob("best.pt")) + list(yolo_models_dir.glob("*.pt")) + list(yolo_models_dir.glob("*.onnx"))
    if candidates:
        return candidates[0]
    
    raise FileNotFoundError(f"No YOLO weights found in {yolo_models_dir}")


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
        
        resolved_weights = Path(weights_path) if weights_path else _find_yolo_weights()
        if not resolved_weights.exists():
            raise FileNotFoundError(f"YOLO weights not found at {resolved_weights}")
            
        LOGGER.info(f"Loading YOLO model from {resolved_weights} on {self.device}")
        self.model = YOLO(str(resolved_weights))

    def predict(self, image_path: str, score_threshold: Optional[float] = None) -> List[Detection]:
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


__all__ = ["YoloDetector", "Detection"]
