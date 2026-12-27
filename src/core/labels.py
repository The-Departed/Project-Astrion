"""Shared vocabulary: object label groups, predicate groups and label helpers."""

from __future__ import annotations

import re
from typing import Dict, FrozenSet, List

_TRACK_SUFFIX = re.compile(r"_\d+$")
_KG_SUFFIX = re.compile(r"_(?:n|v|a|s|r|event|frame)$")

# COCO-2017 classes grouped by their official super-category.
COCO_SUPERCATEGORIES: Dict[str, List[str]] = {
    "person": ["person"],
    "vehicle": ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"],
    "outdoor object": ["traffic light", "fire hydrant", "stop sign", "parking meter", "bench"],
    "animal": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    "accessory": ["backpack", "umbrella", "handbag", "tie", "suitcase"],
    "sports equipment": ["frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
                         "baseball glove", "skateboard", "surfboard", "tennis racket"],
    "kitchenware": ["bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"],
    "food": ["banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
             "donut", "cake"],
    "furniture": ["chair", "couch", "potted plant", "bed", "dining table", "toilet"],
    "electronic device": ["tv", "laptop", "mouse", "remote", "keyboard", "cell phone"],
    "appliance": ["microwave", "oven", "toaster", "sink", "refrigerator"],
    "indoor object": ["book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"],
}
COCO_CLASSES: List[str] = [c for group in COCO_SUPERCATEGORIES.values() for c in group]
SUPERCATEGORY_OF: Dict[str, str] = {
    label: group for group, labels in COCO_SUPERCATEGORIES.items() for label in labels
}

ANIMATE: FrozenSet[str] = frozenset(["person", *COCO_SUPERCATEGORIES["animal"]])
RIDEABLE: FrozenSet[str] = frozenset(
    ["bicycle", "motorcycle", "horse", "elephant", "skateboard", "surfboard", "snowboard", "skis"])
SEATS: FrozenSet[str] = frozenset(["chair", "couch", "bench", "toilet"])
SURFACES: FrozenSet[str] = SEATS | {"dining table", "bed"}
CONTAINERS: FrozenSet[str] = frozenset(
    ["car", "bus", "train", "truck", "boat", "airplane", "bowl", "cup", "wine glass", "sink", "oven",
     "microwave", "refrigerator", "toaster", "suitcase", "backpack", "handbag", "vase"])
HOLDABLE: FrozenSet[str] = frozenset(
    [*COCO_SUPERCATEGORIES["kitchenware"], *COCO_SUPERCATEGORIES["food"], "umbrella", "handbag",
     "suitcase", "frisbee", "sports ball", "kite", "baseball bat", "baseball glove", "tennis racket",
     "remote", "cell phone", "book", "scissors", "teddy bear", "hair drier", "toothbrush"])

# Words people (and the knowledge graph) use for a COCO class.
SYNONYMS: Dict[str, List[str]] = {
    "person": ["human", "man", "woman", "boy", "girl", "people", "child", "someone", "lady", "guy"],
    "couch": ["sofa"],
    "dining table": ["table", "desk"],
    "tv": ["television", "monitor", "screen"],
    "cell phone": ["phone", "mobile phone", "mobile", "smartphone"],
    "bicycle": ["bike"],
    "motorcycle": ["motorbike"],
    "airplane": ["plane", "aeroplane", "aircraft"],
    "sports ball": ["ball"],
    "potted plant": ["plant"],
    "handbag": ["bag", "purse"],
    "suitcase": ["luggage"],
    "tennis racket": ["racket", "racquet"],
    "refrigerator": ["fridge"],
    "donut": ["doughnut"],
    "hair drier": ["hair dryer"],
    "wine glass": ["glass"],
    "cup": ["mug"],
    "teddy bear": ["teddy"],
    "cow": ["cattle"],
}

SPATIAL_PREDICATES: FrozenSet[str] = frozenset(
    ["on", "under", "above", "inside", "contains", "left_of", "right_of", "near", "behind",
     "in_front_of", "overlapping", "exists_in"])
ACTION_PREDICATES: FrozenSet[str] = frozenset(
    ["holding", "riding", "sitting_on", "standing_on", "wearing", "using", "looking_at"])


def base_label(name: str) -> str:
    """Class label of a scene node: ``dog_1`` -> ``dog``, ``sports ball_2`` -> ``sports ball``."""
    return _TRACK_SUFFIX.sub("", str(name)).strip()


def concept_text(node_id: str) -> str:
    """Readable text of a knowledge-graph id: ``cn:sleeping_on_n`` -> ``sleeping on``."""
    text = str(node_id).split(":")[-1]
    return _KG_SUFFIX.sub("", text).replace("_", " ").strip()


def display(name: str) -> str:
    """Spoken form of a scene node: ``person_2`` -> ``person 2``."""
    return str(name).replace("_", " ")
