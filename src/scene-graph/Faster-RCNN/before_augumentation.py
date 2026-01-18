import os
import time
import argparse
import torch
import torchvision
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import CocoDetection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision import transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_convert

############################
# Configuration & CLI args #
############################

parser = argparse.ArgumentParser(description="Train/Evaluate Faster R-CNN on COCO subset")
parser.add_argument("--eval-only", action="store_true", help="Run evaluation without training")
parser.add_argument("--weights", type=str, default="", help="Path to model weights (.pth)")
parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
parser.add_argument("--batch-size", type=int, default=2, help="Training batch size")
args, unknown = parser.parse_known_args()

# Resolve coco_subset relative to workspace root
SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
WORKSPACE_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "..", ".."))
DATA_ROOT = os.path.join(WORKSPACE_ROOT, "coco_subset")

TRAIN_IMG = os.path.join(DATA_ROOT, "train2017")
VAL_IMG   = os.path.join(DATA_ROOT, "val2017")
TRAIN_ANN = os.path.join(DATA_ROOT, "annotations", "instances_train2017.json")
VAL_ANN   = os.path.join(DATA_ROOT, "annotations", "instances_val2017.json")

BATCH_SIZE = args.batch_size
NUM_EPOCHS = args.epochs
LR = 0.005
NUM_WORKERS = 0  # use 0 on Windows to avoid dataloader spawn issues
EVAL_ONLY = args.eval_only
WEIGHTS_PATH = args.weights
############################################

# Enforce GPU-only as requested
assert torch.cuda.is_available(), "CUDA is not available. Please install CUDA-enabled PyTorch and ensure GPU drivers are installed."
device = torch.device("cuda")
print("Using device:", device)

# ============ Dataset (NO augmentation) ============
transform = transforms.Compose([transforms.ToTensor()])

train_dataset = CocoDetection(TRAIN_IMG, TRAIN_ANN, transform=transform)
val_dataset   = CocoDetection(VAL_IMG, VAL_ANN, transform=transform)

def collate_fn(batch):
    return tuple(zip(*batch))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=NUM_WORKERS
)

print(f"Train images: {len(train_dataset)}")
print(f"Val images: {len(val_dataset)}")

# ============ Model ============
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

num_classes = 91  # COCO classes
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

model.to(device)

# Load weights if provided or found
if WEIGHTS_PATH:
    if os.path.isfile(WEIGHTS_PATH):
        print(f"Loading weights from: {WEIGHTS_PATH}")
        state = torch.load(WEIGHTS_PATH, map_location=device)
        model.load_state_dict(state)
    else:
        print(f"Weights path not found: {WEIGHTS_PATH}")
else:
    # Try common locations: current dir and workspace root
    candidates = [
        os.path.join(SCRIPT_DIR, "faster_rcnn_baseline.pth"),
        os.path.join(WORKSPACE_ROOT, "faster_rcnn_baseline.pth"),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            print(f"Loading weights from: {cand}")
            state = torch.load(cand, map_location=device)
            model.load_state_dict(state)
            break

optimizer = torch.optim.SGD(
    [p for p in model.parameters() if p.requires_grad],
    lr=LR,
    momentum=0.9,
    weight_decay=0.0005
)

#################################
# ============ TRAINING =========
#################################
loss_history = []
if not EVAL_ONLY:
    start_time = time.time()

    model.train()
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")

        for images, targets in pbar:
            # Filter out samples without boxes to avoid empty target tensors
            filtered = []
            for img, t in zip(images, targets):
                boxes = []
                labels = []
                for ann in t:
                    x, y, w, h = ann["bbox"]
                    boxes.append([x, y, x + w, y + h])  # xywh -> xyxy
                    labels.append(ann["category_id"])
                if boxes:
                    filtered.append(
                        (
                            img.to(device),
                            {
                                "boxes": torch.tensor(boxes, device=device, dtype=torch.float32),
                                "labels": torch.tensor(labels, device=device, dtype=torch.int64),
                            },
                        )
                    )

            if not filtered:
                continue

            images = [f[0] for f in filtered]
            processed_targets = [f[1] for f in filtered]

            loss_dict = model(images, processed_targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()
            pbar.set_postfix(loss=losses.item())

        avg_loss = epoch_loss / max(len(train_loader), 1)
        loss_history.append(avg_loss)
        print(f"Epoch {epoch+1} Avg Loss: {avg_loss:.4f}")

    training_time = time.time() - start_time
    print(f"Total training time: {training_time/60:.2f} minutes")

    # Save model next to script
    out_path = os.path.join(SCRIPT_DIR, "faster_rcnn_baseline.pth")
    torch.save(model.state_dict(), out_path)
    print(f"Saved weights to {out_path}")

    # ============ LOSS CURVE ============
    plt.figure()
    plt.plot(loss_history, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve (Baseline)")
    plt.savefig(os.path.join(SCRIPT_DIR, "training_loss_curve.png"))
    plt.close()

# ============ COCO mAP EVALUATION ============
model.eval()
coco_gt = val_dataset.coco
results = []

with torch.no_grad():
    for idx, (images, targets) in enumerate(tqdm(val_loader, desc="Evaluating")):
        image = images[0].to(device)
        outputs = model([image])[0]

        boxes = box_convert(outputs["boxes"], "xyxy", "xywh")
        scores = outputs["scores"]
        labels = outputs["labels"]

        # Derive image_id from dataset order (batch_size=1 ensures alignment)
        try:
            image_id = int(val_dataset.ids[idx])
        except Exception:
            # Fallback: attempt from targets if present
            if targets and len(targets) > 0 and len(targets[0]) > 0 and "image_id" in targets[0][0]:
                image_id = int(targets[0][0]["image_id"])
            else:
                continue

        for i in range(len(scores)):
            results.append({
                "image_id": image_id,
                "category_id": int(labels[i]),
                "bbox": boxes[i].cpu().tolist(),
                "score": scores[i].item()
            })

# Run COCO evaluation
coco_dt = coco_gt.loadRes(results)
coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

# ============ VISUALIZATION ============
pred_dir = os.path.join(SCRIPT_DIR, "predictions")
os.makedirs(pred_dir, exist_ok=True)

model.eval()
image, _ = val_dataset[0]
with torch.no_grad():
    output = model([image.to(device)])[0]

img_np = image.permute(1, 2, 0).numpy()
plt.imshow(img_np)
for box in output["boxes"][:5]:
    x1, y1, x2, y2 = box.cpu().numpy()
    plt.gca().add_patch(
        plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red", linewidth=2)
    )
plt.axis("off")
plt.savefig(os.path.join(pred_dir, "sample_prediction.png"))
plt.close()

print("Training, evaluation & visualization complete")
