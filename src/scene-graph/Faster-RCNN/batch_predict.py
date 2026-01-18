#!/usr/bin/env python
"""
Batch inference script - detect objects in multiple images
Usage: python batch_predict.py <image_folder> [--weights <path>] [--threshold <score>] [--output <folder>]
"""

import sys
import argparse
from pathlib import Path
from tqdm import tqdm

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from inference import FasterRCNNPredictor, print_predictions


def main():
    parser = argparse.ArgumentParser(description="Batch detect objects in images")
    parser.add_argument("image_folder", help="Path to folder containing images")
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to trained weights (.pth file)"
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
        help="Path to save annotated images (default: predictions/ folder)"
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=None,
        help="Device to use (default: auto-detect)"
    )
    parser.add_argument(
        "--extensions",
        default="jpg,jpeg,png,bmp",
        help="Image extensions to process (comma-separated)"
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Maximum number of images to process"
    )
    
    args = parser.parse_args()
    
    # Validate input folder
    image_folder = Path(args.image_folder)
    if not image_folder.is_dir():
        print(f"✗ Folder not found: {image_folder}")
        sys.exit(1)
    
    # Find images
    extensions = args.extensions.split(',')
    image_files = []
    for ext in extensions:
        image_files.extend(image_folder.glob(f"*.{ext}"))
        image_files.extend(image_folder.glob(f"*.{ext.upper()}"))
    
    image_files = sorted(set(image_files))
    if args.max_images:
        image_files = image_files[:args.max_images]
    
    if not image_files:
        print(f"✗ No images found in: {image_folder}")
        sys.exit(1)
    
    print(f"Found {len(image_files)} images")
    
    # Find weights if not provided
    weights_path = args.weights
    if not weights_path:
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
    
    # Create output folder
    output_folder = Path(args.output) if args.output else Path(__file__).parent / 'predictions' / 'batch'
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Process all images
    all_predictions = []
    print(f"\nProcessing {len(image_files)} images...\n")
    
    for image_path in tqdm(image_files, desc="Detecting objects"):
        try:
            predictions, output_img = predictor.predict_and_annotate(
                image_path,
                output_path=output_folder / f"pred_{image_path.stem}.jpg",
                score_threshold=args.threshold
            )
            all_predictions.append({
                'image': str(image_path),
                'detections': len(predictions['boxes']),
                'predictions': predictions
            })
        except Exception as e:
            print(f"✗ Error processing {image_path}: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("BATCH PROCESSING SUMMARY")
    print("="*60)
    print(f"Processed: {len(all_predictions)} images")
    print(f"Total detections: {sum(p['detections'] for p in all_predictions)}")
    print(f"Avg detections per image: {sum(p['detections'] for p in all_predictions) / len(all_predictions):.1f}")
    print(f"Output folder: {output_folder}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
