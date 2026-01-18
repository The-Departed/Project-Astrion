#!/usr/bin/env python
"""
Example usage of the FasterRCNNPredictor class
Demonstrates how to use the inference module programmatically
"""

import sys
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from inference import FasterRCNNPredictor, print_predictions
from coco_classes import COCO_CLASSES


def example_1_single_image():
    """Example 1: Predict on a single image"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Single Image Inference")
    print("="*70)
    
    # Initialize predictor with trained weights
    predictor = FasterRCNNPredictor(
        weights_path="faster_rcnn_baseline.pth",
        device="cuda",
        conf_threshold=0.5
    )
    
    # Path to a test image
    image_path = Path(__file__).parent.parent.parent.parent / "coco_subset/val2017/000000000776.jpg"
    
    if not image_path.exists():
        print(f"⚠ Image not found: {image_path}")
        return
    
    # Run inference
    predictions = predictor.predict(str(image_path))
    
    # Print results
    print_predictions(predictions)
    
    # Visualize and save
    predictor.visualize(str(image_path), predictions, output_path="example_single.jpg")


def example_2_batch_inference():
    """Example 2: Batch inference on multiple images"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Batch Inference")
    print("="*70)
    
    predictor = FasterRCNNPredictor(
        weights_path="faster_rcnn_baseline.pth",
        device="cuda",
        conf_threshold=0.3
    )
    
    # Image folder
    image_folder = Path(__file__).parent.parent.parent.parent / "coco_subset/val2017"
    
    if not image_folder.exists():
        print(f"⚠ Folder not found: {image_folder}")
        return
    
    # Find images
    images = sorted(image_folder.glob("*.jpg"))[:5]  # First 5 images
    
    if not images:
        print("⚠ No images found")
        return
    
    print(f"Processing {len(images)} images...\n")
    
    total_detections = 0
    for img_path in images:
        predictions = predictor.predict(str(img_path))
        detections = len(predictions['boxes'])
        total_detections += detections
        print(f"  {img_path.name}: {detections} detections")
    
    print(f"\nTotal detections across all images: {total_detections}")


def example_3_custom_threshold():
    """Example 3: Use different confidence thresholds"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Variable Confidence Thresholds")
    print("="*70)
    
    predictor = FasterRCNNPredictor(weights_path="faster_rcnn_baseline.pth")
    
    image_path = Path(__file__).parent.parent.parent.parent / "coco_subset/val2017/000000000776.jpg"
    
    if not image_path.exists():
        return
    
    # Test different thresholds
    thresholds = [0.9, 0.7, 0.5, 0.3, 0.1]
    
    print(f"Image: {image_path.name}\n")
    print(f"{'Threshold':<12} {'Detections':<15}")
    print("-" * 27)
    
    for threshold in thresholds:
        predictions = predictor.predict(str(image_path), score_threshold=threshold)
        count = len(predictions['boxes'])
        print(f"{threshold:<12.1f} {count:<15}")


def example_4_access_predictions():
    """Example 4: Access and process predictions programmatically"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Programmatic Access to Predictions")
    print("="*70)
    
    predictor = FasterRCNNPredictor(weights_path="faster_rcnn_baseline.pth")
    
    image_path = Path(__file__).parent.parent.parent.parent / "coco_subset/val2017/000000000776.jpg"
    
    if not image_path.exists():
        return
    
    predictions = predictor.predict(str(image_path), score_threshold=0.3)
    
    # Process predictions
    print(f"Total objects detected: {len(predictions['boxes'])}\n")
    
    # Group by class
    class_counts = {}
    for class_name in predictions['class_names']:
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    print("Objects by class:")
    for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {class_name}: {count}")
    
    # Print all detections
    print(f"\nDetailed detections:")
    for i, (box, label, score, class_name) in enumerate(zip(
        predictions['boxes'],
        predictions['labels'],
        predictions['scores'],
        predictions['class_names']
    ), 1):
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        print(f"  {i}. {class_name:20s} Score: {score:.3f}  "
              f"Position: ({int(x1)}, {int(y1)})  "
              f"Size: {int(width)}x{int(height)}")


def example_5_compare_thresholds():
    """Example 5: Save predictions at different thresholds"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Compare Predictions at Different Thresholds")
    print("="*70)
    
    predictor = FasterRCNNPredictor(weights_path="faster_rcnn_baseline.pth")
    
    image_path = Path(__file__).parent.parent.parent.parent / "coco_subset/val2017/000000000776.jpg"
    
    if not image_path.exists():
        return
    
    thresholds = [0.7, 0.5, 0.3]
    output_dir = Path(__file__).parent / "predictions" / "threshold_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for threshold in thresholds:
        predictions = predictor.predict(str(image_path), score_threshold=threshold)
        output_path = output_dir / f"predictions_threshold_{threshold}.jpg"
        predictor.visualize(str(image_path), predictions, output_path=str(output_path))
        print(f"✓ Saved {threshold} threshold: {len(predictions['boxes'])} detections")


if __name__ == "__main__":
    print("Faster R-CNN Inference Examples")
    print("This script demonstrates various ways to use the inference module")
    
    # Run examples
    # Uncomment the ones you want to run:
    
    example_1_single_image()
    # example_2_batch_inference()
    # example_3_custom_threshold()
    # example_4_access_predictions()
    # example_5_compare_thresholds()
    
    print("\n" + "="*70)
    print("Examples completed!")
    print("="*70 + "\n")
