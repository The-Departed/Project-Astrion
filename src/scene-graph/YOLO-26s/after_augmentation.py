import os
import argparse
from ultralytics import YOLO

# Resolve paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "..", ".."))

def main():
    parser = argparse.ArgumentParser(description="Train YOLO26s on COCO (Augmented)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="Device (e.g. 0, cpu)")
    parser.add_argument("--project", type=str, default="runs/detect", help="Project name")
    parser.add_argument("--name", type=str, default="yolo26s_coco_augmented", help="Run name")
    args = parser.parse_args()

    data_yaml_path = os.path.join(SCRIPT_DIR, "coco_local.yaml")
    
    # Check if we need to generate the yaml (re-use the same one)
    if not os.path.exists(data_yaml_path):
        data_root = os.path.join(WORKSPACE_ROOT, "coco_subset").replace("\\", "/")
        print(f"Generating {data_yaml_path} pointing to {data_root}...")
        with open(data_yaml_path, "w") as f:
            f.write(f"path: {data_root} # dataset root dir\n")
            f.write("train: train2017 # train images (relative to 'path') \n")
            f.write("val: val2017 # val images (relative to 'path') \n")
            f.write("test:  # test images (optional)\n")
            f.write("\n")
            f.write("# Classes\n")
            f.write("names:\n")
            from .coco_classes import COCO_CLASSES
            for i, name in enumerate(COCO_CLASSES):
                f.write(f"  {i}: {name}\n")

    # Load model
    # Using 'yolo26s.pt' as requested.
    model = YOLO("yolo26s.pt") 

    # Train with aggressive augmentations enabled
    print("Starting training with augmentations enabled...")
    results = model.train(
        data=data_yaml_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        # Augmentation Hyperparameters
        fliplr=0.5,   # Image flip left-right (probability)
        mosaic=1.0,   # Mosaic (probability)
        mixup=0.1,    # MixUp (probability)
        hsv_h=0.015,  # Image HSV-Hue augmentation (fraction)
        hsv_s=0.7,    # Image HSV-Saturation augmentation (fraction)
        hsv_v=0.4,    # Image HSV-Value augmentation (fraction)
        degrees=10.0, # Image rotation (+/- deg)
        translate=0.1, # Image translation
        scale=0.5,    # Image scaling
    )
    
    print(f"Training completed. Best weights saved at: {results.save_dir}/weights/best.pt")

    # Validation
    print("Running validation...")
    metrics = model.val()
    print(f"mAP50-95: {metrics.box.map}")
    print(f"mAP50: {metrics.box.map50}")

    # Results location
    print(f"Check {results.save_dir} for:")
    print(" - confusion_matrix.png")
    print(" - results.png (Loss curves)")
    print(" - val_batch0_pred.jpg (Sample predictions)")

if __name__ == "__main__":
    main()
