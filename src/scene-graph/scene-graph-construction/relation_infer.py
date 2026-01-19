"""Spatial predicate inference heuristics for scene graph construction."""

from __future__ import annotations

from typing import List, Tuple

BBox = Tuple[float, float, float, float]


def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection(b1: BBox, b2: BBox) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(b1: BBox, b2: BBox) -> float:
    inter = _intersection(b1, b2)
    denom = _area(b1) + _area(b2) - inter
    return inter / denom if denom > 0 else 0.0


def is_inside(inner: BBox, outer: BBox, margin: float = 0.0) -> bool:
    return (
        inner[0] >= outer[0] - margin
        and inner[1] >= outer[1] - margin
        and inner[2] <= outer[2] + margin
        and inner[3] <= outer[3] + margin
    )


def relative_position(b1: BBox, b2: BBox) -> Tuple[float, float]:
    cx1 = (b1[0] + b1[2]) / 2.0
    cy1 = (b1[1] + b1[3]) / 2.0
    cx2 = (b2[0] + b2[2]) / 2.0
    cy2 = (b2[1] + b2[3]) / 2.0
    return cx1 - cx2, cy1 - cy2


def infer_predicate(b_sub: BBox, b_obj: BBox) -> str:
    """Infer a coarse spatial predicate based on bounding boxes.

    Predicate vocabulary (small and simple):
    - overlapping
    - inside
    - on
    - under
    - left_of
    - right_of
    - near
    """

    iou_score = iou(b_sub, b_obj)
    if iou_score > 0.5:
        return "overlapping"
    if is_inside(b_sub, b_obj, margin=0.0):
        return "inside"

    dx, dy = relative_position(b_sub, b_obj)
    vert_gap = dy
    horiz_gap = dx

    # Vertical relations
    if vert_gap < 0 and abs(vert_gap) > abs(horiz_gap):
        return "on"
    if vert_gap > 0 and abs(vert_gap) > abs(horiz_gap):
        return "under"

    # Horizontal relations
    if horiz_gap < 0:
        return "left_of"
    if horiz_gap > 0:
        return "right_of"

    return "near"


__all__ = ["infer_predicate", "iou", "is_inside", "relative_position"]
