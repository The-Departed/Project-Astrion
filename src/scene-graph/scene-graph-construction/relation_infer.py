"""Neural spatial predicate inference using ViT and Transformer context."""

from __future__ import annotations

import logging
from typing import List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from detector import Detection

LOGGER = logging.getLogger(__name__)

# Basic spatial predicates similar to previous heuristic vocabulary
PREDICATE_VOCAB = [
    "overlapping",
    "inside",
    "on",
    "under",
    "left_of",
    "right_of",
    "near",
]


class ObjectFeatureExtractor(nn.Module):
    """Uses a pretrained Vision Transformer to extract features from cropped regions."""
    
    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        
        # We load a small, lightweight Vision Transformer (ViT-b_16 since standard torchvision supports it easily)
        # We use weights="DEFAULT" for ImageNet pretraining
        LOGGER.info("Loading pretrained Vision Transformer (ViT-B/16)...")
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        # We only need the backbone for features, so we can discard the head or just use the model's standard forward mechanism that outputs [B, 1000]. Actually, replacing the head:
        self.vit.heads = nn.Identity()  # Outputs 768-dim vector (the CLS token basically)
        self.vit.to(self.device)
        self.vit.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def forward(self, image: Image.Image, detections: List[Detection]) -> torch.Tensor:
        """Extract object feature vectors for a list of bounding boxes."""
        if not detections:
            return torch.empty((0, 768), device=self.device)
            
        crops = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = max(x1 + 1, int(x2))
            y2 = max(y1 + 1, int(y2))
            
            crop = image.crop((x1, y1, x2, y2))
            crops.append(self.transform(crop))
            
        batch = torch.stack(crops).to(self.device)
        with torch.no_grad():
            features = self.vit(batch)
            
        return features


class ObjectContextModel(nn.Module):
    """Transformer Encoder to add image-wide context to object features."""
    
    def __init__(self, feature_dim: int = 768, hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        # Reduce dimension first
        self.proj = nn.Linear(feature_dim + 4, hidden_dim)  # +4 for bbox coords
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=4, 
            dim_feedforward=hidden_dim * 2,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, features: torch.Tensor, bboxes: torch.Tensor, img_size: Tuple[int, int]) -> torch.Tensor:
        """
        features: [N, 768]
        bboxes: [N, 4] absolute coordinates
        img_size: (width, height)
        """
        if features.size(0) == 0:
            return torch.empty((0, self.proj.out_features), device=features.device)
            
        # Normalize bounding boxes
        w, h = img_size
        norm_bboxes = bboxes.clone()
        norm_bboxes[:, 0::2] /= w
        norm_bboxes[:, 1::2] /= h
        
        # Concatenate features with positional encoding (normalized bboxes)
        x = torch.cat([features, norm_bboxes], dim=-1)
        x = self.proj(x)
        
        # Add batch dimension: [1, N, D]
        x = x.unsqueeze(0)
        context_features = self.transformer(x)
        
        # Return [N, D]
        return context_features.squeeze(0)


class RelationPredictorMLP(nn.Module):
    """MLP classifier to predict relation between two contextualized objects."""
    
    def __init__(self, hidden_dim: int = 256, num_classes: int = len(PREDICATE_VOCAB)):
        super().__init__()
        # Input is concat of subject and object features
        input_dim = hidden_dim * 2
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, sub_features: torch.Tensor, obj_features: torch.Tensor) -> torch.Tensor:
        """Returns logit scores for relations."""
        x = torch.cat([sub_features, obj_features], dim=-1)
        logits = self.mlp(x)
        return logits


class NeuralRelationPredictor(nn.Module):
    """Full neural scene graph relation predictor pipeline."""
    
    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        self.feature_extractor = ObjectFeatureExtractor(device)
        self.context_model = ObjectContextModel().to(device)
        self.relation_mlp = RelationPredictorMLP().to(device)
        self.context_model.eval()
        self.relation_mlp.eval()

    def predict_relations(self, image: Image.Image, detections: List[Detection]) -> List[Tuple[int, int, str, float]]:
        """
        Returns list of tuples: (subject_idx, object_idx, predicate_name, predicate_score)
        """
        num_dets = len(detections)
        if num_dets < 2:
            return []
            
        # Extract base ViT features
        features = self.feature_extractor(image, detections)
        
        # Build tensor of absolute bounding boxes
        bboxes = torch.tensor([det.bbox for det in detections], dtype=torch.float32, device=self.device)
        
        # Contextualize features
        context_features = self.context_model(features, bboxes, image.size)
        
        # Predict pairwise relations
        relations = []
        with torch.no_grad():
            for i in range(num_dets):
                for j in range(num_dets):
                    if i == j:
                        continue
                        
                    sub_feat = context_features[i].unsqueeze(0)
                    obj_feat = context_features[j].unsqueeze(0)
                    
                    logits = self.relation_mlp(sub_feat, obj_feat)
                    probs = torch.softmax(logits, dim=-1).squeeze(0)
                    
                    score, class_idx = probs.max(0)
                    pred_name = PREDICATE_VOCAB[class_idx.item()]
                    
                    relations.append((i, j, pred_name, score.item()))
                    
        return relations


__all__ = ["NeuralRelationPredictor", "PREDICATE_VOCAB"]
