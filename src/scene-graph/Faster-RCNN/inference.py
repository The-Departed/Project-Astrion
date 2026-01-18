"""
Object Detection Inference Module
Predicts bounding boxes and object classes for input images using Faster R-CNN
"""

import torch
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torchvision.models as models
from torchvision.ops import box_convert
from torchvision.transforms import functional as F

from coco_classes import get_class_name, COCO_CLASSES


class FasterRCNNPredictor:
    """Faster R-CNN predictor for object detection"""
    
    def __init__(self, weights_path=None, device=None, conf_threshold=0.5):
        """
        Initialize the predictor
        
        Args:
            weights_path: Path to trained weights (.pth file)
            device: 'cuda' or 'cpu' (auto-detects if None)
            conf_threshold: Confidence threshold for filtering predictions
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.conf_threshold = conf_threshold
        self.model = self._load_model(weights_path)
        print(f"✓ Model loaded on {self.device}")
        print(f"✓ Confidence threshold: {conf_threshold}")
    
    def _load_model(self, weights_path):
        """Load Faster R-CNN with COCO weights"""
        model = models.detection.fasterrcnn_resnet50_fpn(weights=None)
        
        # Update head for 91 COCO classes (including background)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, 91
        )
        
        # Load weights if provided
        if weights_path:
            weights_path = Path(weights_path)
            if weights_path.exists():
                print(f"Loading weights from: {weights_path}")
                state_dict = torch.load(weights_path, map_location=self.device)
                model.load_state_dict(state_dict)
            else:
                print(f"⚠ Weights file not found: {weights_path}")
        
        model.to(self.device)
        model.eval()
        return model
    
    def _preprocess_image(self, image_path):
        """Load and preprocess image"""
        image = Image.open(image_path).convert("RGB")
        image_array = np.array(image)
        tensor = F.to_tensor(image).to(self.device)
        return tensor, image_array, image.size  # (H, W, C), original size: (W, H)
    
    def predict(self, image_path, score_threshold=None):
        """
        Predict bounding boxes and classes for an image
        
        Args:
            image_path: Path to input image
            score_threshold: Override default confidence threshold
            
        Returns:
            dict with keys: 'boxes', 'labels', 'scores', 'class_names', 'image_shape'
        """
        threshold = score_threshold or self.conf_threshold
        
        # Load image
        image_tensor, image_array, original_size = self._preprocess_image(image_path)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model([image_tensor])[0]
        
        # Filter by threshold
        mask = outputs['scores'] > threshold
        boxes = outputs['boxes'][mask].cpu().numpy()  # xyxy format
        scores = outputs['scores'][mask].cpu().numpy()
        labels = outputs['labels'][mask].cpu().numpy()
        
        # Get class names
        class_names = [get_class_name(int(label)) for label in labels]
        
        results = {
            'boxes': boxes,  # xyxy format: [[x1, y1, x2, y2], ...]
            'labels': labels.astype(int),
            'scores': scores,
            'class_names': class_names,
            'image_shape': image_array.shape,  # (H, W, C)
            'image_path': str(image_path)
        }
        
        return results
    
    def visualize(self, image_path, predictions=None, output_path=None, score_threshold=None):
        """
        Visualize predictions on image
        
        Args:
            image_path: Path to input image
            predictions: Pre-computed predictions (if None, will run predict())
            output_path: Path to save visualization (if None, displays)
            score_threshold: Override confidence threshold
            
        Returns:
            PIL Image with annotations
        """
        if predictions is None:
            predictions = self.predict(image_path, score_threshold)
        
        image_array = predictions['image_shape']
        image = Image.open(image_path).convert("RGB")
        H, W = image.height, image.width
        
        # Create figure
        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(image)
        
        # Draw boxes and labels
        for i, (box, label, score, class_name) in enumerate(zip(
            predictions['boxes'],
            predictions['labels'],
            predictions['scores'],
            predictions['class_names']
        )):
            x1, y1, x2, y2 = box
            width = x2 - x1
            height = y2 - y1
            
            # Random color per detection
            color = np.random.rand(3,)
            
            # Draw box
            rect = patches.Rectangle((x1, y1), width, height, 
                                     linewidth=2, edgecolor=color, facecolor='none')
            ax.add_patch(rect)
            
            # Draw label
            label_text = f"{class_name} ({score:.2f})"
            ax.text(x1, y1 - 5, label_text, fontsize=9, 
                   bbox=dict(boxstyle='round', facecolor=color, alpha=0.7))
        
        ax.set_title(f"Detected {len(predictions['boxes'])} objects", fontsize=14, fontweight='bold')
        ax.axis('off')
        
        # Save or display
        if output_path:
            plt.savefig(output_path, bbox_inches='tight', dpi=100)
            print(f"✓ Visualization saved to: {output_path}")
        else:
            plt.show()
        
        plt.close()
        return image
    
    def predict_and_annotate(self, image_path, output_path=None, score_threshold=None):
        """
        Predict and save annotated image with bounding boxes
        
        Args:
            image_path: Input image path
            output_path: Output image path (if None, uses predictions/)
            score_threshold: Confidence threshold
            
        Returns:
            predictions dict and output image path
        """
        predictions = self.predict(image_path, score_threshold)
        
        if output_path is None:
            output_path = Path(__file__).parent / 'predictions' / f"pred_{Path(image_path).stem}.jpg"
            output_path.parent.mkdir(exist_ok=True)
        
        self.visualize(image_path, predictions, output_path)
        return predictions, str(output_path)


def print_predictions(predictions):
    """Pretty print predictions"""
    print("\n" + "="*60)
    print(f"Image: {predictions['image_path']}")
    print(f"Image Shape: {predictions['image_shape']}")
    print(f"Detections: {len(predictions['boxes'])}")
    print("="*60)
    
    if len(predictions['boxes']) == 0:
        print("No objects detected.")
    else:
        print(f"{'Obj':<5} {'Class':<20} {'Score':<8} {'Box (x1,y1,x2,y2)':<30}")
        print("-"*60)
        for i, (box, class_name, score) in enumerate(zip(
            predictions['boxes'],
            predictions['class_names'],
            predictions['scores']
        ), 1):
            box_str = f"({box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f})"
            print(f"{i:<5} {class_name:<20} {score:<8.3f} {box_str:<30}")
    print("="*60 + "\n")
