"""Bounding-box geometry. Boxes are [x1, y1, x2, y2]; y grows downwards."""

from __future__ import annotations

from typing import Sequence, Tuple


def area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Sequence[float], b: Sequence[float]) -> float:
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def containment(a: Sequence[float], b: Sequence[float]) -> float:
    """Fraction of ``a`` that lies within ``b``."""
    return intersection(a, b) / area(a) if area(a) > 0 else 0.0


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def center(b: Sequence[float]) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def box_gap(a: Sequence[float], b: Sequence[float]) -> float:
    """Shortest distance between two boxes; 0 when they touch or overlap."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return (dx * dx + dy * dy) ** 0.5


def are_close(a: Sequence[float], b: Sequence[float]) -> bool:
    """The gap is small compared with the larger object, the natural landmark of the two."""
    return box_gap(a, b) <= 0.4 * max(area(a), area(b)) ** 0.5


def shares_column(a: Sequence[float], b: Sequence[float]) -> bool:
    """One box is mostly above or below the other, not diagonally off to its side."""
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    return overlap >= 0.5 * min(a[2] - a[0], b[2] - b[0])


def rests_on(a: Sequence[float], b: Sequence[float]) -> bool:
    """``a`` sits on ``b``: it is higher, over it horizontally, and its base touches it."""
    width = max(a[2] - a[0], 1e-6)
    h_overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / width
    tolerance = 0.1 * min(a[3] - a[1], b[3] - b[1])
    base_touches = b[1] - tolerance <= a[3] <= b[3] + tolerance
    return h_overlap >= 0.5 and base_touches and center(a)[1] < center(b)[1]
