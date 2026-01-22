import os
import time
import argparse
import random
import torch
import torchvision
import matplotlib.pyplot as plt
import numpy as np

from torchvision.datasets import CocoDetection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader
from tqdm import tqdm
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_convert
import torchvision.transforms.functional as F

#################################
# CLI ARGUMENTS
#################################
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch-size", type=int, default=2)
parser.add_argument("--eval-only", action="store_true")
args = parser.parse_args()

#################################
# PATHS
#################################
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..", ".."))
DATA_ROOT = os.path.join(WORKSPACE_ROOT, "coco_subset")

TRAIN_IMG = os.path.join(DATA_ROOT, "train2017")
VAL_IMG   = os.path.join(DATA_ROOT, "val2017")
TRAIN_ANN = os.path.join(DATA_ROOT, "annotations", "instances_train2017.json")
VAL_ANN   = os.path.join(DATA_ROOT, "annotations", "instances_val2017.json")

#################################
# DEVICE
#################################
assert torch.cuda.is_available(), "CUDA required"
device = torch.device("cuda")
print("Using device:", device)

#################################
# AUGMENTATION TRANSFORM
#################################
class TrainTransform:
    def __call__(self, image, target):
        image = F.to_tensor(image)

        # Horizontal flip
        if random.random() < 0.5:
            image = F.hflip(image)
            w = image.shape[2]
            boxes = target["boxes"]
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            target["boxes"] = boxes

        return image, target


class ValTransform:
    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target


train_tf = TrainTransform()
val_tf = ValTransform()

#################################
# DATASETS
#################################
train_dataset = CocoDetection(TRAIN_IMG, TRAIN_ANN)
val_dataset   = CocoDetection(VAL_IMG, VAL_ANN)

def collate_fn(batch):
    return tuple(zip(*batch))

train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    collate_fn=collate_fn,
    num_workers=0
)

print(f"Train images: {len(train_dataset)}")
print(f"Val images: {len(val_dataset)}")

#################################
# MODEL
#################################
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

num_classes = 91
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

model.to(device)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.005,
    momentum=0.9,
    weight_decay=0.0005
)

#################################
# TRAINING
#################################
loss_history = []

if not args.eval_only:
    print("\n===== TRAINING STARTED =====")
    start = time.time()
    model.train()

    for epoch in range(args.epochs):
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for images, targets in pbar:
            batch = []

            for img, anns in zip(images, targets):
                boxes, labels = [], []

                for ann in anns:
                    x, y, w, h = ann["bbox"]
                    boxes.append([x, y, x + w, y + h])
                    labels.append(ann["category_id"])

                if len(boxes) == 0:
                    continue

                target = {
                    "boxes": torch.tensor(boxes, dtype=torch.float32),
                    "labels": torch.tensor(labels, dtype=torch.int64),
                }

                img, target = train_tf(img, target)

                batch.append((
                    img.to(device),
                    {
                        "boxes": target["boxes"].to(device),
                        "labels": target["labels"].to(device),
                    }
                ))

            if len(batch) == 0:
                continue

            images = [b[0] for b in batch]
            targets = [b[1] for b in batch]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")

    print(f"Training finished in {(time.time() - start)/60:.2f} minutes")

    torch.save(model.state_dict(), os.path.join(SCRIPT_DIR, "faster_rcnn_augmented.pth"))
    print("Model saved")

    plt.plot(loss_history, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.savefig(os.path.join(SCRIPT_DIR, "loss_curve.png"))
    plt.close()

#################################
# COCO EVALUATION
#################################
print("\n===== EVALUATION =====")
model.eval()
coco_gt = val_dataset.coco
results = []

with torch.no_grad():
    for idx, (images, targets) in enumerate(tqdm(val_loader)):
        img = images[0]
        img, _ = val_tf(img, {})

        output = model([img.to(device)])[0]

        boxes = box_convert(output["boxes"], "xyxy", "xywh")
        scores = output["scores"]
        labels = output["labels"]

        image_id = int(val_dataset.ids[idx])

        for i in range(len(scores)):
            results.append({
                "image_id": image_id,
                "category_id": int(labels[i]),
                "bbox": boxes[i].cpu().tolist(),
                "score": scores[i].item()
            })

coco_dt = coco_gt.loadRes(results)
coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

#################################
# VISUALIZATION
#################################
print("\n===== SAVING SAMPLE PREDICTION =====")
img, _ = val_dataset[0]
img_t, _ = val_tf(img, {})

with torch.no_grad():
    pred = model([img_t.to(device)])[0]

img_np = img_t.permute(1, 2, 0).numpy()
plt.imshow(img_np)

for box in pred["boxes"][:5]:
    x1, y1, x2, y2 = box.cpu().numpy()
    plt.gca().add_patch(
        plt.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor="red", linewidth=2)
    )

plt.axis("off")
plt.savefig(os.path.join(SCRIPT_DIR, "sample_prediction.png"))
plt.close()

print("DONE ✅")
