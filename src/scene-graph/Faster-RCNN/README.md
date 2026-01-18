# Faster R-CNN Inference Module

This folder contains the trained Faster R-CNN model and inference utilities for object detection.

## Files

- **`before_augumentation.py`** - Training and evaluation script
- **`inference.py`** - Core inference module with `FasterRCNNPredictor` class
- **`predict.py`** - Single image inference CLI
- **`batch_predict.py`** - Batch inference for multiple images
- **`coco_classes.py`** - COCO dataset class definitions (80 classes)
- **`predictions/`** - Output folder for detection visualizations
- **`faster_rcnn_baseline.pth`** - Trained model weights (if present)

## Quick Start

### Single Image Prediction

```bash
python predict.py <image_path> [--threshold 0.5] [--output <path>] [--weights <path>]
```

**Example:**

```bash
python predict.py ../../../coco_subset/val2017/000000000001.jpg --threshold 0.5
```

### Batch Prediction

```bash
python batch_predict.py <image_folder> [--threshold 0.5] [--output <folder>] [--weights <path>]
```

**Example:**

```bash
python batch_predict.py ../../../coco_subset/val2017 --threshold 0.5 --max-images 50
```

## Python API

### Basic Usage

```python
from inference import FasterRCNNPredictor, print_predictions

# Initialize predictor
predictor = FasterRCNNPredictor(
    weights_path="faster_rcnn_baseline.pth",
    conf_threshold=0.5
)

# Run inference on an image
predictions = predictor.predict("path/to/image.jpg")

# Print results
print_predictions(predictions)

# Visualize and save
predictor.visualize("path/to/image.jpg", predictions, output_path="output.jpg")
```

### Advanced Usage

```python
# Predict with custom threshold
predictions = predictor.predict("image.jpg", score_threshold=0.7)

# Access detection data
for box, label, score, class_name in zip(
    predictions['boxes'],
    predictions['labels'],
    predictions['scores'],
    predictions['class_names']
):
    print(f"{class_name}: {score:.2f} at {box}")

# Predict and annotate in one call
predictions, output_path = predictor.predict_and_annotate(
    "image.jpg",
    output_path="annotated.jpg"
)
```

## Output Format

The `predict()` method returns a dictionary with:

```python
{
    'boxes': np.array([[x1, y1, x2, y2], ...]),  # xyxy format in pixels
    'labels': np.array([1, 2, 3, ...]),          # COCO class IDs
    'scores': np.array([0.95, 0.87, ...]),       # Confidence scores [0-1]
    'class_names': ['person', 'car', ...],       # Human-readable class names
    'image_shape': (height, width, channels),    # Image dimensions
    'image_path': 'path/to/image.jpg'            # Input image path
}
```

## COCO Classes

The model supports 80 COCO classes including:

- People: `person`
- Vehicles: `car`, `bicycle`, `bus`, `train`, `truck`, `motorcycle`, `airplane`
- Animals: `dog`, `cat`, `horse`, `cow`, `bird`, `bear`, `zebra`, `giraffe`
- Objects: `bottle`, `cup`, `chair`, `laptop`, `phone`, `backpack`, `handbag`
- And 62 more...

See `coco_classes.py` for the complete list.

## Requirements

- PyTorch with torchvision
- opencv-python
- matplotlib
- numpy
- tqdm
- PIL

## GPU Support

The module automatically detects and uses GPU (CUDA) if available. To force CPU:

```bash
python predict.py image.jpg --device cpu
```

## Model Details

- **Architecture:** Faster R-CNN with ResNet50 backbone + FPN
- **Classes:** 91 (90 COCO + background)
- **Input:** RGB images (variable size)
- **Output:** Bounding boxes (xyxy format) + class labels + confidence scores

## Notes

- Confidence threshold (default 0.5) filters out low-confidence predictions
- Bounding boxes are in `xyxy` format: `[x_min, y_min, x_max, y_max]`
- All coordinates are in absolute pixel values
- Class ID 0 is background (not shown in predictions)
