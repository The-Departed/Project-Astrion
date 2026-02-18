from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

try:
    from ultralytics import YOLO
    import torch
except ImportError:
    # Only raise error if actually trying to run inference
    pass

from .coco_classes import get_class_name


@dataclass
class Detection:
    """Single object detection compatible with scene graph builder."""
    label: str
    bbox: List[float]  # [x1, y1, x2, y2]
    score: float

class YOLOPredictor:
    """Runs YOLOv8/26s inference and returns filtered detections."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        score_threshold: float = 0.2,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.score_threshold = score_threshold
        
        # Resolve weights path
        if not weights_path:
            # Default to yolo26s.pt if no path provided.
            weights_path = "yolo26s.pt"
            
        self.model = YOLO(weights_path)
        # YOLO handles device internally usually, but we can be explicit
        self.model.to(self.device)

    def predict(self, image_path: str, score_threshold: Optional[float] = None) -> List[Detection]:
        """
        Run inference on a single image.
        
        Args:
            image_path: Path to the image file.
            score_threshold: Confidence threshold for filtering detections.
            
        Returns:
            List of Detection objects.
        """
        threshold = score_threshold if score_threshold is not None else self.score_threshold
        
        # Run inference
        results = self.model(image_path, conf=threshold, verbose=False)
        
        detections: List[Detection] = []
        
        # Process results
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get box coordinates in xyxy format
                xyxy = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                
                label = get_class_name(class_id)
                
                detections.append(
                    Detection(
                        label=label,
                        bbox=xyxy,
                        score=confidence
                    )
                )
                
        return detections

def print_predictions(detections: List[Detection]):
    """Helper to print detections."""
    print(f"Found {len(detections)} objects:")
    for det in detections:
        print(f" - {det.label}: {det.score:.2f} at {det.bbox}")
