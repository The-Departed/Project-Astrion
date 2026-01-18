#!/usr/bin/env python
"""
Simple inference CLI for object detection
Usage: python predict.py <image_path> [--weights <path>] [--threshold <score>] [--output <path>]
"""

import sys
import argparse
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from inference import FasterRCNNPredictor, print_predictions


def main():
    parser = argparse.ArgumentParser(description="Detect objects in an image")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to trained weights (.pth file). Auto-searches if not provided."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for detections (default: 0.5)"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to save annotated image (default: predictions/ folder)"
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=None,
        help="Device to use (default: auto-detect)"
    )
    
    args = parser.parse_args()
    
    # Validate input image
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"✗ Image not found: {image_path}")
        sys.exit(1)
    
    # Find weights if not provided
    weights_path = args.weights
    if not weights_path:
        # Search common locations
        search_paths = [
            Path(__file__).parent / "faster_rcnn_baseline.pth",
            Path(__file__).parent.parent.parent.parent / "faster_rcnn_baseline.pth",
        ]
        for p in search_paths:
            if p.exists():
                weights_path = str(p)
                break
    
    # Initialize predictor
    print(f"Loading model...")
    predictor = FasterRCNNPredictor(
        weights_path=weights_path,
        device=args.device,
        conf_threshold=args.threshold
    )
    
    # Run inference
    print(f"\nProcessing image: {image_path}")
    predictions, output_img = predictor.predict_and_annotate(
        image_path,
        output_path=args.output,
        score_threshold=args.threshold
    )
    
    # Print results
    print_predictions(predictions)
    print(f"Annotated image saved to: {output_img}")


if __name__ == "__main__":
    main()
