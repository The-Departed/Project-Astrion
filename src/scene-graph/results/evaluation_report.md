# Faster R-CNN Evaluation Report

**Date:** January 19, 2026  
**Model:** Faster R-CNN ResNet50 FPN  
**Dataset:** COCO Subset (5000 train / 1000 val images)  
**Device:** CUDA (GPU)  
**Weights:** `faster_rcnn_baseline.pth`

## Evaluation Results

### Average Precision (AP)

| Metric | IoU       | Area   | Value |
| ------ | --------- | ------ | ----- |
| AP     | 0.50:0.95 | all    | 0.193 |
| AP     | 0.50      | all    | 0.381 |
| AP     | 0.75      | all    | 0.176 |
| AP     | 0.50:0.95 | small  | 0.115 |
| AP     | 0.50:0.95 | medium | 0.229 |
| AP     | 0.50:0.95 | large  | 0.258 |

### Average Recall (AR)

| Metric | IoU       | Area   | Max Dets | Value |
| ------ | --------- | ------ | -------- | ----- |
| AR     | 0.50:0.95 | all    | 1        | 0.197 |
| AR     | 0.50:0.95 | all    | 10       | 0.317 |
| AR     | 0.50:0.95 | all    | 100      | 0.336 |
| AR     | 0.50:0.95 | small  | 100      | 0.206 |
| AR     | 0.50:0.95 | medium | 100      | 0.371 |
| AR     | 0.50:0.95 | large  | 100      | 0.440 |

## Key Findings

- **Primary Metric (AP@[0.50:0.95]):** 0.193
  - Indicates moderate detection performance across IoU thresholds
  - Strong performance at IoU=0.50 (AP=0.381)
- **Object Size Performance:**
  - Large objects: Best performance (AP=0.258)
  - Medium objects: Good performance (AP=0.229)
  - Small objects: Challenging (AP=0.115)

- **Recall Analysis:**
  - AR@100 = 0.336: Model detects ~34% of objects correctly (any confidence)
  - Strong recall for medium/large objects (0.371/0.440)
  - Limited recall for small objects (0.206)

## Performance Summary

The model demonstrates:
✓ Acceptable performance for large and medium objects  
✓ GPU-accelerated inference working correctly  
✓ Evaluation pipeline stable and reproducible

⚠ Small object detection needs improvement (AP=0.115)  
⚠ Could benefit from longer training or data augmentation

## Files Generated

- `evaluation_metrics.json` - Detailed metrics in JSON format
- `sample_prediction.png` - Sample visualization with bounding boxes
- `evaluation_report.md` - This report
- `training_loss_curve.png` - Training loss progression (from earlier training)
