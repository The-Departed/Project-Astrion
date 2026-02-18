"""Detector wrapper for Faster R-CNN outputs.
Loads the trained Faster R-CNN model and runs inference to produce detections
with labels, bounding boxes, and confidence scores.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image
from torchvision import models
from torchvision.transforms import functional as F

LOGGER = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single object detection."""

    label: str
    bbox: List[float]  # [x1, y1, x2, y2]
    score: float


def _resolve_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_weights_path(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        candidate = Path(explicit)
        if candidate.exists():
            return candidate
    frcnn_dir = Path(__file__).resolve().parents[1] / "Faster-RCNN"
    candidates = [
        frcnn_dir / "faster_rcnn_baseline.pth",
        _resolve_project_root() / "faster_rcnn_baseline.pth",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _load_coco_classes() -> List[str]:
    """Load COCO class names from the Faster-RCNN module; fallback to defaults."""
    frcnn_dir = Path(__file__).resolve().parents[1] / "Faster-RCNN"
    sys.path.insert(0, str(frcnn_dir))
    try:
        from coco_classes import COCO_CLASSES  # type: ignore
    except Exception:
        # Fallback minimal list aligned to torchvision contiguous labels
        COCO_CLASSES = [
            "__background__",
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "airplane",
            "bus",
            "train",
            "truck",
            "boat",
            "traffic light",
            "fire hydrant",
            "street sign",
            "stop sign",
            "parking meter",
            "bench",
            "bird",
            "cat",
            "dog",
            "horse",
            "sheep",
            "cow",
            "elephant",
            "bear",
            "zebra",
            "giraffe",
            "hat",
            "backpack",
            "umbrella",
            "shoe",
            "eye glasses",
            "handbag",
            "tie",
            "suitcase",
            "frisbee",
            "skis",
            "snowboard",
            "sports ball",
            "kite",
            "baseball bat",
            "baseball glove",
            "skateboard",
            "surfboard",
            "tennis racket",
            "bottle",
            "plate",
            "wine glass",
            "cup",
            "fork",
            "knife",
            "spoon",
            "bowl",
            "banana",
            "apple",
            "sandwich",
            "orange",
            "broccoli",
            "carrot",
            "hot dog",
            "pizza",
            "donut",
            "cake",
            "chair",
            "couch",
            "potted plant",
            "bed",
            "mirror",
            "dining table",
            "window",
            "desk",
            "toilet",
            "door",
            "tv",
            "laptop",
            "mouse",
            "remote",
            "keyboard",
            "cell phone",
            "microwave",
            "oven",
            "toaster",
            "sink",
            "refrigerator",
            "blender",
            "book",
            "clock",
            "vase",
            "scissors",
            "teddy bear",
            "hair drier",
            "toothbrush",
            "hair brush",
        ]
    finally:
        if str(frcnn_dir) in sys.path:
            sys.path.remove(str(frcnn_dir))
    return COCO_CLASSES  # type: ignore


class FasterRCNNDetector:
    """Runs Faster R-CNN inference and returns filtered detections."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        score_threshold: float = 0.2,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.score_threshold = score_threshold
        self.class_names = _load_coco_classes()
        self.model = self._load_model(weights_path)
        self.model.to(self.device)
        self.model.eval()

    def _load_model(self, weights_path: Optional[str]):
        model = models.detection.fasterrcnn_resnet50_fpn(weights=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, 91
        )
        resolved = _resolve_weights_path(weights_path)
        if resolved is None:
            raise FileNotFoundError("Trained Faster R-CNN weights not found.")
        state = torch.load(resolved, map_location=self.device)
        model.load_state_dict(state)
        return model

    def predict(self, image_path: str, score_threshold: Optional[float] = None) -> List[Detection]:
        image = Image.open(image_path).convert("RGB")
        tensor = F.to_tensor(image).to(self.device)
        threshold = score_threshold if score_threshold is not None else self.score_threshold
        with torch.no_grad():
            output = self.model([tensor])[0]
        scores = output["scores"].cpu()
        boxes = output["boxes"].cpu()
        labels = output["labels"].cpu()
        mask = scores >= threshold
        detections: List[Detection] = []
        for score, box, label in zip(scores[mask], boxes[mask], labels[mask]):
            class_id = int(label.item())
            class_name = self.class_names[class_id] if 0 <= class_id < len(self.class_names) else f"Unknown ({class_id})"
            detections.append(
                Detection(
                    label=class_name,
                    bbox=[float(x) for x in box.tolist()],
                    score=float(score.item()),
                )
            )
        return detections


def _load_yolo_classes() -> List[str]:
    """Load COCO class names for YOLO; fallback to defaults."""
    yolo_dir = Path(__file__).resolve().parents[1] / "YOLO-26s"
    sys.path.insert(0, str(yolo_dir))
    try:
        from coco_classes import COCO_CLASSES
    except Exception:
        # Fallback to standard COCO 80 classes
        COCO_CLASSES = [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
            "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
            "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
            "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
        ]
    finally:
        if str(yolo_dir) in sys.path:
            sys.path.remove(str(yolo_dir))
    return COCO_CLASSES


class YOLODetector:
    """Runs YOLO inference and returns filtered detections."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        score_threshold: float = 0.2,
    ) -> None:
        # Import dynamically to avoid strict dependency if not using YOLO
        yolo_dir = Path(__file__).resolve().parents[1] / "YOLO-26s"
        sys.path.insert(0, str(yolo_dir))
        try:
            from inference import YOLOPredictor
            self.predictor = YOLOPredictor(weights_path=weights_path, device=device, score_threshold=score_threshold)
        except ImportError as e:
            LOGGER.error("Failed to import YOLOPredictor: %s", e)
            raise
        finally:
            if str(yolo_dir) in sys.path:
                sys.path.remove(str(yolo_dir))

    def predict(self, image_path: str, score_threshold: Optional[float] = None) -> List[Detection]:
        # The adapter in inference.py returns Detection objects compatible with this module's Detection class
        # because we defined an identical dataclass there. However, strictly speaking, they are different types.
        # We should convert them to ensure type safety if needed, or rely on duck typing.
        # Since Python dataclasses with same fields aren't automatically same type, let's reconstruct.
        
        raw_detections = self.predictor.predict(image_path, score_threshold)
        
        # Convert to local Detection type
        return [
            Detection(
                label=d.label,
                bbox=d.bbox,
                score=d.score
            ) for d in raw_detections
        ]


__all__ = ["FasterRCNNDetector", "YOLODetector", "Detection"]
