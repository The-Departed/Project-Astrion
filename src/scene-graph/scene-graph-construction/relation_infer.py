"""Neural relation prediction for scene graphs.

    crop -> ViT-B/16 (optional) --+
    class label -> embedding -----+-> context transformer over objects
    normalised box ---------------+          |
                                    pairwise concat + pair geometry
                                             |
                                  context transformer over pairs
                                             |
                                       MLP -> softmax -> predicate

The model is only used with a trained checkpoint (see ``train_relations.py``). Without
one, relations come from ``geometry_relations.py``: an untrained network would only
produce random predicates.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from PIL import Image

from geometry_relations import Relation, infer_geometric_relations
from src.core.labels import ACTION_PREDICATES, ANIMATE, COCO_CLASSES, base_label

LOGGER = logging.getLogger(__name__)

NO_RELATION = "no_relation"
PREDICATE_VOCAB = [
    NO_RELATION, "on", "under", "above", "inside", "near", "behind", "in_front_of", "left_of",
    "right_of", "holding", "riding", "sitting_on", "standing_on", "wearing", "using", "looking_at",
]
LABEL_VOCAB = ["<other>", *COCO_CLASSES]
LABEL_INDEX = {label: i for i, label in enumerate(LABEL_VOCAB)}
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "relation_model" / "relation_model.ckpt"
MAX_OBJECTS = 20  # pairs grow with the square of this

# Directions are exact from the boxes, so geometry answers those; the network adds what boxes
# alone cannot tell. in_front_of and looking_at are left out: on the VRD test set their
# predictions were too often wrong, or too rare to check.
NEURAL_ONLY = (ACTION_PREDICATES - {"looking_at"}) | {"behind"}


def label_ids(labels: Sequence[str]) -> torch.Tensor:
    return torch.tensor([LABEL_INDEX.get(base_label(l), 0) for l in labels], dtype=torch.long)


def box_features(boxes: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """[N, 7] scale-free box description: corners, width, height, area."""
    w, h = max(size[0], 1), max(size[1], 1)
    b = boxes / boxes.new_tensor([w, h, w, h])
    bw, bh = (b[:, 2] - b[:, 0]).clamp(min=1e-4), (b[:, 3] - b[:, 1]).clamp(min=1e-4)
    return torch.cat([b, bw[:, None], bh[:, None], (bw * bh)[:, None]], dim=-1)


def pair_geometry(boxes: torch.Tensor, sub: torch.Tensor, obj: torch.Tensor) -> torch.Tensor:
    """[P, 9] geometry of each (subject, object) box pair, invariant to image size."""
    a, b = boxes[sub], boxes[obj]
    aw, ah = (a[:, 2] - a[:, 0]).clamp(min=1.0), (a[:, 3] - a[:, 1]).clamp(min=1.0)
    bw, bh = (b[:, 2] - b[:, 0]).clamp(min=1.0), (b[:, 3] - b[:, 1]).clamp(min=1.0)
    dx = ((a[:, 0] + a[:, 2]) - (b[:, 0] + b[:, 2])) / 2
    dy = ((a[:, 1] + a[:, 3]) - (b[:, 1] + b[:, 3])) / 2
    iw = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp(min=0)
    ih = (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp(min=0)
    inter, area_a, area_b = iw * ih, aw * ah, bw * bh
    return torch.stack([
        (dx / bw).clamp(-5, 5), (dy / bh).clamp(-5, 5), torch.log(aw / bw), torch.log(ah / bh),
        inter / area_a, inter / area_b, inter / (area_a + area_b - inter),
        ((a[:, 3] - b[:, 1]) / bh).clamp(-5, 5), ((a[:, 1] - b[:, 3]) / bh).clamp(-5, 5),
    ], dim=-1)


def all_pairs(n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    idx = [(i, j) for i in range(n) for j in range(n) if i != j]
    t = torch.tensor(idx, dtype=torch.long).reshape(-1, 2)
    return t[:, 0], t[:, 1]


class ObjectFeatureExtractor:
    """ImageNet ViT-B/16 features (768-d) of each detected region."""

    def __init__(self, device: torch.device):
        from torchvision import models, transforms

        self.device = device
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        self.vit.heads = nn.Identity()
        self.vit.to(device).eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def __call__(self, image: Image.Image, boxes: Sequence[Sequence[float]]) -> torch.Tensor:
        crops = []
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            crops.append(self.transform(image.crop((x1, y1, max(x1 + 1, int(x2)), max(y1 + 1, int(y2))))))
        return self.vit(torch.stack(crops).to(self.device))


class RelationModel(nn.Module):
    """Object context transformer, pair context transformer and predicate classifier."""

    def __init__(self, visual_dim: int = 0, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.config = {"visual_dim": visual_dim, "hidden_dim": hidden_dim,
                       "num_layers": num_layers, "dropout": dropout}
        self.label_emb = nn.Embedding(len(LABEL_VOCAB), hidden_dim)
        self.obj_proj = nn.Linear(hidden_dim + 7 + visual_dim, hidden_dim)
        self.object_context = self._encoder(hidden_dim, num_layers, dropout)
        self.pair_proj = nn.Sequential(nn.Linear(2 * hidden_dim + 9, hidden_dim), nn.GELU())
        self.pair_context = self._encoder(hidden_dim, 1, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(PREDICATE_VOCAB)))

    @staticmethod
    def _encoder(dim: int, layers: int, dropout: float) -> nn.TransformerEncoder:
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 2, dropout, batch_first=True, norm_first=True)
        return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, labels, boxes, size, sub, obj, visual: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One image. Returns [P, len(PREDICATE_VOCAB)] logits for the pairs (sub, obj)."""
        parts = [self.label_emb(labels), box_features(boxes, size)]
        if self.config["visual_dim"]:
            if visual is None:
                raise ValueError("This checkpoint was trained with ViT features but none were given.")
            parts.append(visual)
        objects = self.object_context(self.obj_proj(torch.cat(parts, dim=-1))[None])[0]
        pairs = self.pair_proj(torch.cat([objects[sub], objects[obj], pair_geometry(boxes, sub, obj)], dim=-1))
        context = self.pair_context(pairs[None])[0]
        return self.classifier(torch.cat([pairs, context], dim=-1))


class RelationPredictor:
    """Trained relation model combined with geometry, or geometry alone without a checkpoint."""

    def __init__(self, device: torch.device, checkpoint: Optional[Path] = None, min_score: float = 0.5):
        self.device = device
        self.min_score = min_score
        self.model: Optional[RelationModel] = None
        self.extractor: Optional[ObjectFeatureExtractor] = None

        path = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
        if not path.exists():
            if checkpoint:
                raise FileNotFoundError(f"Relation checkpoint not found: {path}")
            LOGGER.warning("No trained relation model at %s; using geometry rules only.", path)
            return
        state = torch.load(path, map_location=device, weights_only=True)
        if state["predicates"] != PREDICATE_VOCAB or state["labels"] != LABEL_VOCAB:
            raise ValueError(f"{path} was trained with a different vocabulary. Retrain it.")
        self.model = RelationModel(**state["config"]).to(device).eval()
        self.model.load_state_dict(state["model"])
        if state["config"]["visual_dim"]:
            self.extractor = ObjectFeatureExtractor(device)

    @property
    def mode(self) -> str:
        return "neural+geometry" if self.model else "geometry"

    @torch.no_grad()
    def predict_relations(self, image: Image.Image, detections) -> List[Relation]:
        """[(subject_idx, object_idx, predicate, score)] for every ordered pair."""
        if len(detections) < 2:
            return []
        geometric = infer_geometric_relations(detections)
        if self.model is None:
            return geometric

        keep = sorted(range(len(detections)), key=lambda i: -detections[i].score)[:MAX_OBJECTS]
        boxes = [detections[i].bbox for i in keep]
        sub, obj = (t.to(self.device) for t in all_pairs(len(keep)))
        logits = self.model(
            label_ids([detections[i].label for i in keep]).to(self.device),
            torch.tensor(boxes, dtype=torch.float32, device=self.device), image.size, sub, obj,
            self.extractor(image, boxes) if self.extractor else None)
        probs = logits.softmax(-1)

        relations, seen = list(geometric), {(i, j, p) for i, j, p, _ in geometric}
        for row, i, j in zip(probs, sub.tolist(), obj.tolist()):
            score, cls = row.max(0)
            predicate, i, j = PREDICATE_VOCAB[int(cls)], keep[i], keep[j]
            if predicate not in NEURAL_ONLY or float(score) < self.min_score or (i, j, predicate) in seen:
                continue
            if predicate in ACTION_PREDICATES and base_label(detections[i].label) not in ANIMATE:
                continue
            relations.append((i, j, predicate, float(score)))
        return relations


__all__ = ["RelationPredictor", "RelationModel", "PREDICATE_VOCAB", "LABEL_VOCAB", "DEFAULT_CHECKPOINT"]
