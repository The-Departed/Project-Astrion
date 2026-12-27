"""
Spatial validation: does a predicate agree with the bounding boxes?
"""

from typing import Callable, Dict, List

from src.core.geometry import are_close, box_gap, center, containment, intersection, iou
from .refinement_config import IOU_THRESHOLD


def _touching(a, b) -> bool:
    """Boxes overlap, or are separated by no more than 10% of the smaller object's size."""
    size = min(max(a[2] - a[0], a[3] - a[1]), max(b[2] - b[0], b[3] - b[1]))
    return box_gap(a, b) <= 0.1 * size


def _higher(a, b) -> bool:
    return center(a)[1] < center(b)[1]


# Predicates missing here (behind, looking_at, ...) cannot be judged from 2-D boxes.
_CHECKS: Dict[str, Callable] = {
    "left_of": lambda a, b: center(a)[0] < center(b)[0],
    "right_of": lambda a, b: center(a)[0] > center(b)[0],
    "above": _higher,
    "under": lambda a, b: _higher(b, a) or _touching(a, b),
    "on": lambda a, b: _touching(a, b) and (_higher(a, b) or containment(a, b) >= 0.5),
    "inside": lambda a, b: containment(a, b) >= 0.5,
    "contains": lambda a, b: containment(b, a) >= 0.5,
    "overlapping": lambda a, b: intersection(a, b) > 0,
    "near": are_close,
    "holding": are_close,  # within reach of an arm
    "wearing": _touching,
    "using": are_close,
    "riding": lambda a, b: _touching(a, b) and a[1] < b[3],
    "sitting_on": lambda a, b: _touching(a, b) and a[1] < b[3],
    "standing_on": lambda a, b: _touching(a, b) and a[1] < b[3],
}


class SpatialValidator:
    """Validates spatial relationships between bounding boxes."""

    @staticmethod
    def calculate_iou(bbox1: List[float], bbox2: List[float]) -> float:
        return iou(bbox1, bbox2)

    def is_redundant(self, bbox_subject: List[float], bbox_object: List[float]) -> bool:
        """Nearly identical boxes usually mean one object was detected twice."""
        return iou(bbox_subject, bbox_object) > IOU_THRESHOLD

    def validate_spatial_relation(self, predicate: str, bbox_subject: List[float],
                                  bbox_object: List[float]) -> bool:
        """False only when the boxes contradict the predicate."""
        check = _CHECKS.get(predicate)
        if check is None or not bbox_subject or not bbox_object:
            return True
        return bool(check(bbox_subject, bbox_object))
