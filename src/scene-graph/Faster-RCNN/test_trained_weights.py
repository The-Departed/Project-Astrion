#!/usr/bin/env python
"""
Quick test to verify trained weights are loaded and working
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from inference import FasterRCNNPredictor, print_predictions

# Path to trained weights
weights_path = Path(__file__).parent.parent.parent.parent.parent / "faster_rcnn_baseline.pth"

print(f"Weights file: {weights_path}")
print(f"Exists: {weights_path.exists()}")

if weights_path.exists():
    print("\n✓ Loading model with YOUR trained weights...")
    
    predictor = FasterRCNNPredictor(
        weights_path=str(weights_path),
        device='cuda',
        conf_threshold=0.2  # Lower threshold to detect more objects
    )
    
    # Test image
    test_image = Path(__file__).parent.parent.parent.parent.parent / "coco_subset/val2017/000000000776.jpg"
    
    if test_image.exists():
        print(f"\nRunning inference on: {test_image.name}")
        predictions = predictor.predict(str(test_image))
        print_predictions(predictions)
        
        # Save visualization
        output_path = Path(__file__).parent / "predictions" / "test_with_trained_weights.jpg"
        predictor.visualize(str(test_image), predictions, output_path=str(output_path))
        print(f"\n✓ Saved to: {output_path}")
    else:
        print(f"✗ Test image not found: {test_image}")
else:
    print(f"✗ Weights file not found: {weights_path}")
