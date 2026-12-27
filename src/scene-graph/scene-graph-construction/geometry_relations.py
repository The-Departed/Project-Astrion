"""Rule-based relations from bounding-box geometry.

These rules are deterministic and need no training. They are the baseline that is
always available, and the fallback for pairs the trained relation model is unsure of.
Image coordinates: y grows downwards.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

from src.core.geometry import (  # noqa: E402
    are_close, area, box_gap, center, containment, intersection, iou, rests_on, shares_column)
from src.core.labels import (  # noqa: E402
    ANIMATE, COCO_SUPERCATEGORIES, CONTAINERS, HOLDABLE, RIDEABLE, SEATS, SURFACES, base_label)

Relation = Tuple[int, int, str, float]


# Things this big stand on the floor. Their boxes meet a table's edge when it hides them.
_FLOOR_STANDING = {"person", "chair", "couch", "bed", "dining table", "toilet", "bench", "refrigerator",
                   "oven", *COCO_SUPERCATEGORIES["vehicle"]}


def _supported(sub: str, a, obj: str, b) -> bool:
    if sub in _FLOOR_STANDING and obj in SURFACES:
        return False
    return rests_on(a, b) or (obj in SURFACES and containment(a, b) >= 0.8 and area(a) < 0.5 * area(b))


def _action(sub: str, a, obj: str, b) -> Tuple[str, float] | None:
    if sub == "person" and obj in RIDEABLE:
        if box_gap(a, b) == 0 and center(a)[1] < center(b)[1] and a[0] < center(b)[0] < a[2] + (b[2] - b[0]) / 2:
            if a[3] > b[1]:
                return "riding", 0.7
    if sub in ANIMATE and obj in SEATS and intersection(a, b) > 0:
        if rests_on(a, b) or containment(a, b) >= 0.5:
            return "sitting_on", 0.65
        if sub == "person" and containment(b, a) >= 0.5:  # the person hides most of the seat
            return "sitting_on", 0.55
    if sub == "person" and obj in HOLDABLE:
        w, h = a[2] - a[0], a[3] - a[1]
        reach = (a[0] - 0.1 * w, a[1] - 0.1 * h, a[2] + 0.1 * w, a[3])
        if containment(b, reach) >= 0.5 and area(b) < 0.5 * area(a):
            return "holding", 0.55
        # An open umbrella is wider than its holder and mostly above the head.
        if obj == "umbrella" and box_gap(a, b) == 0 and center(b)[1] < center(a)[1] and shares_column(a, b):
            return "holding", 0.55
    return None


def pair_relations(sub: str, a, obj: str, b) -> List[Tuple[str, float]]:
    """Every relation that holds from ``sub`` (box ``a``) to ``obj`` (box ``b``)."""
    sub, obj = base_label(sub), base_label(obj)
    found: List[Tuple[str, float]] = []

    action = _action(sub, a, obj, b)
    if action:
        found.append(action)
    reverse = _action(obj, b, sub, a)

    if reverse and reverse[0] in ("riding", "sitting_on"):
        found.append(("under", 0.6))
    elif not action and not reverse:
        if containment(a, b) >= 0.9 and obj in CONTAINERS and area(a) < 0.8 * area(b):
            found.append(("inside", 0.8))
        elif containment(b, a) >= 0.9 and sub in CONTAINERS and area(b) < 0.8 * area(a):
            found.append(("contains", 0.8))
        elif _supported(sub, a, obj, b):
            found.append(("on", 0.75))
        elif _supported(obj, b, sub, a):
            found.append(("under", 0.75))
        elif iou(a, b) > 0.5 or containment(a, b) >= 0.8 or containment(b, a) >= 0.8:
            found.append(("overlapping", 0.7))
        else:
            (ax, ay), (bx, by) = center(a), center(b)
            dx, dy = ax - bx, ay - by
            clarity = max(abs(dx), abs(dy)) / (abs(dx) + abs(dy) + 1e-6)  # 0.5 diagonal .. 1.0 aligned
            score = 0.4 + 0.5 * clarity
            if abs(dx) >= abs(dy) or not (shares_column(a, b) or dx == 0):
                found.append(("left_of" if dx < 0 else "right_of", score))
            else:
                found.append(("above" if dy < 0 else "under", score))

    if are_close(a, b):
        found.append(("near", 0.6))
    return found


def infer_geometric_relations(detections) -> List[Relation]:
    relations: List[Relation] = []
    for i, sub in enumerate(detections):
        for j, obj in enumerate(detections):
            if i != j:
                relations.extend((i, j, pred, score) for pred, score in
                                 pair_relations(sub.label, sub.bbox, obj.label, obj.bbox))
    # Something seated is not also resting on whatever stands in front of the seat.
    seated = {i for i, _, predicate, _ in relations if predicate in ("sitting_on", "riding")}
    wrong = {(i, j) for i, j, predicate, _ in relations if predicate == "on" and i in seated}
    return [r for r in relations if not (r[2] == "on" and (r[0], r[1]) in wrong)
            and not (r[2] == "under" and (r[1], r[0]) in wrong)]
