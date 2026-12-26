"""Train and evaluate the scene-graph relation model.

Supported annotations (``--format`` is detected from the file):
  * VRD scene graphs  ``sg_train_annotations.json`` (Johnson et al. / Stanford VRD)
  * Visual Genome     ``relationships.json`` (pass ``--image-data image_data.json``)

    python train_relations.py --annotations sg_train_annotations.json --test sg_test_annotations.json

Labels + boxes are enough to train. Add ``--images DIR`` to also use ViT-B/16 features
of every region (much slower; a GPU is recommended).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from relation_infer import (  # noqa: E402
    DEFAULT_CHECKPOINT, LABEL_INDEX, LABEL_VOCAB, PREDICATE_VOCAB, RelationModel, all_pairs)
from src.core.labels import SYNONYMS  # noqa: E402

PREDICATE_ALIASES = {
    "on": ["on", "on top of", "lying on", "laying on", "parked on"],
    "under": ["under", "below", "beneath", "underneath"],
    "above": ["above", "over"],
    "inside": ["in", "inside", "inside of", "within"],
    "near": ["near", "next to", "beside", "by", "adjacent to", "standing near", "standing next to",
             "sitting near", "sitting next to", "parked near", "parked next to"],
    "behind": ["behind", "in back of"],
    "in_front_of": ["in front of", "on front of", "before"],
    "left_of": ["left of", "on the left of", "to the left of"],
    "right_of": ["right of", "on the right of", "to the right of"],
    "holding": ["holding", "carrying", "holding up", "holds", "swinging"],
    "riding": ["riding", "riding on", "driving", "ride"],
    "sitting_on": ["sitting on", "sitting in", "sits on", "sitting at", "sit on"],
    "standing_on": ["standing on", "standing in", "walking on", "running on", "stands on"],
    "wearing": ["wearing", "wears", "has on", "wear"],
    "using": ["using", "playing with", "playing", "eating", "talking on", "typing on"],
    "looking_at": ["looking at", "watching", "facing"],
}
TO_PREDICATE = {alias: name for name, aliases in PREDICATE_ALIASES.items() for alias in aliases}
TO_LABEL = {**{alias: label for label, aliases in SYNONYMS.items() for alias in aliases},
            **{label: label for label in LABEL_VOCAB}}


def coco_label(name: str) -> int:
    name = name.lower().strip()
    for candidate in (name, name[:-1] if name.endswith("s") else name):
        if candidate in TO_LABEL:
            return LABEL_INDEX.get(TO_LABEL[candidate], 0)
    return 0


def load_samples(path: Path, image_data: Path | None, max_objects: int):
    """[{image, size, labels, boxes, pairs: {(i, j): predicate_id}}]"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    sizes = {}
    if image_data:
        sizes = {d["image_id"]: (d["width"], d["height"]) for d in json.loads(Path(image_data).read_text())}
    samples = []
    for entry in data:
        relations, objects = [], []
        if entry.get("objects") is not None:  # VRD: relations point into a shared object list
            for o in entry["objects"]:
                b = o["bbox"]
                objects.append((o["names"][0], b["x"], b["y"], b["w"], b["h"]))
            relations = [(r["objects"][0], r["relationship"], r["objects"][1]) for r in entry["relationships"]]
            size, image = (entry["width"], entry["height"]), entry["filename"]
        else:  # Visual Genome: objects are embedded in each relation
            index = {}
            for r in entry["relationships"]:
                ends = []
                for o in (r["subject"], r["object"]):
                    if o["object_id"] not in index:
                        index[o["object_id"]] = len(objects)
                        name = o.get("name") or (o.get("names") or [""])[0]
                        objects.append((name, o["x"], o["y"], o["w"], o["h"]))
                    ends.append(index[o["object_id"]])
                relations.append((ends[0], r["predicate"], ends[1]))
            size, image = sizes.get(entry["image_id"]), f"{entry['image_id']}.jpg"
            if size is None:
                if not objects:
                    continue
                size = (max(o[1] + o[3] for o in objects), max(o[2] + o[4] for o in objects))

        pairs = {}
        for s, name, o in relations:
            predicate = TO_PREDICATE.get(name.lower().strip())
            if predicate and s != o:
                pairs.setdefault((s, o), PREDICATE_VOCAB.index(predicate))
        used = sorted({i for pair in pairs for i in pair})[:max_objects]
        remap = {old: new for new, old in enumerate(used)}
        pairs = {(remap[s], remap[o]): p for (s, o), p in pairs.items() if s in remap and o in remap}
        if not pairs:
            continue
        samples.append({
            "image": image, "size": size, "pairs": pairs,
            "labels": torch.tensor([coco_label(objects[i][0]) for i in used]),
            "boxes": torch.tensor([[x, y, x + w, y + h] for _, x, y, w, h in (objects[i] for i in used)],
                                  dtype=torch.float32)})
    return samples


def add_visual_features(samples, images: Path, cache: Path, device) -> None:
    from PIL import Image
    from relation_infer import ObjectFeatureExtractor

    store = torch.load(cache, weights_only=True) if cache.exists() else {}
    extractor = None
    for n, s in enumerate(samples):
        if s["image"] not in store:
            extractor = extractor or ObjectFeatureExtractor(device)
            image = Image.open(images / s["image"]).convert("RGB")
            store[s["image"]] = extractor(image, s["boxes"].tolist()).cpu()
            if n % 500 == 0:
                print(f"  ViT features {n}/{len(samples)}", flush=True)
        s["visual"] = store[s["image"]]
    torch.save(store, cache)


def forward(model, s, sub, obj, device, label_dropout=0.0):
    labels = s["labels"]
    if label_dropout:  # teaches the model to cope with classes it has not seen
        labels = labels.masked_fill(torch.rand(len(labels)) < label_dropout, 0)
    visual = s["visual"].to(device) if "visual" in s else None
    return model(labels.to(device), s["boxes"].to(device), s["size"], sub.to(device), obj.to(device), visual)


@torch.no_grad()
def evaluate(model, samples, device, prior):
    """Predicate classification on annotated pairs, against a most-frequent-class baseline."""
    model.eval()
    hits, top3, total, majority = Counter(), 0, Counter(), 0
    for s in samples:
        sub, obj = all_pairs(len(s["boxes"]))
        logits = forward(model, s, sub, obj, device).cpu()
        logits[:, 0] = -1e9  # a relation is known to exist here
        position = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(sub, obj))}
        for pair, target in s["pairs"].items():
            row = logits[position[pair]]
            total[target] += 1
            hits[target] += int(row.argmax()) == target
            top3 += target in row.topk(3).indices.tolist()
            majority += target == prior
    n = sum(total.values())
    recall = {PREDICATE_VOCAB[c]: round(hits[c] / total[c], 3) for c in sorted(total)}
    return {"pairs": n, "accuracy": round(sum(hits.values()) / n, 4), "top3_accuracy": round(top3 / n, 4),
            "mean_recall": round(sum(recall.values()) / len(recall), 4),
            "majority_baseline": round(majority / n, 4), "recall": recall,
            "support": {PREDICATE_VOCAB[c]: total[c] for c in sorted(total)}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--test", type=Path, help="Held-out annotations; default: 10%% of the training images")
    p.add_argument("--image-data", type=Path, help="Visual Genome image_data.json (image sizes)")
    p.add_argument("--images", type=Path, help="Image folder; enables ViT features")
    p.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16, help="Images per optimiser step")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--max-objects", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = load_samples(args.annotations, args.image_data, args.max_objects)
    random.shuffle(train)
    cut = max(1, len(train) // 10)
    val, train = train[:cut], train[cut:]
    test = load_samples(args.test, args.image_data, args.max_objects) if args.test else None
    if args.images:
        for name, split in (("train", train + val), ("test", test or [])):
            add_visual_features(split, args.images, args.output.with_suffix(f".{name}_vit.pt"), args.device)

    counts = Counter(t for s in train for t in s["pairs"].values())
    prior = counts.most_common(1)[0][0]
    # Rare actions matter as much as the very common "on": damp the class imbalance.
    weight = torch.ones(len(PREDICATE_VOCAB))
    for c, n in counts.items():
        weight[c] = (counts[prior] / n) ** 0.35
    weight[0] = 0.5
    print(f"train {len(train)} / val {len(val)} images, {sum(counts.values())} relations", flush=True)

    model = RelationModel(visual_dim=768 if args.images else 0, hidden_dim=args.hidden_dim).to(args.device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(train) // args.batch_size + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=steps, pct_start=0.1)

    best, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        start, running = time.time(), 0.0
        for k in range(0, len(train), args.batch_size):
            outputs, targets = [], []
            for s in train[k:k + args.batch_size]:
                sub, obj = all_pairs(len(s["boxes"]))
                target = torch.tensor([s["pairs"].get((int(i), int(j)), 0) for i, j in zip(sub, obj)])
                logits = forward(model, s, sub, obj, args.device, label_dropout=0.1)
                # Unlabelled pairs may still be related, so sample only some as "no relation".
                positive = target > 0
                rate = min(1.0, float(positive.sum()) / max(1, int((~positive).sum())))
                chosen = positive | (torch.rand(len(target)) < rate)
                outputs.append(logits[chosen.to(args.device)])
                targets.append(target[chosen])
            loss = F.cross_entropy(torch.cat(outputs), torch.cat(targets).to(args.device),
                                   weight=weight.to(args.device), label_smoothing=0.05)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            running += loss.item()
        metrics = evaluate(model, val, args.device, prior)
        print(f"epoch {epoch}: loss {running / (len(train) / args.batch_size):.3f} "
              f"val acc {metrics['accuracy']} mean recall {metrics['mean_recall']} "
              f"({time.time() - start:.0f}s)", flush=True)
        score = metrics["accuracy"] + metrics["mean_recall"]
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    report = {"annotations": args.annotations.name, "visual_features": bool(args.images),
              "train_images": len(train), "validation": evaluate(model, val, args.device, prior)}
    if test:
        report["test"] = {"images": len(test), **evaluate(model, test, args.device, prior)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "config": model.config, "predicates": PREDICATE_VOCAB,
                "labels": LABEL_VOCAB}, args.output)
    args.output.with_name("metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
