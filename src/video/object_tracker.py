from collections import defaultdict


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)


def _center_distance(a, b):
    """Centre distance as a fraction of the average box diagonal."""
    dx = (a[0] + a[2] - b[0] - b[2]) / 2
    dy = (a[1] + a[3] - b[1] - b[3]) / 2
    diag = sum(((x[2] - x[0]) ** 2 + (x[3] - x[1]) ** 2) ** 0.5 for x in (a, b)) / 2
    return (dx * dx + dy * dy) ** 0.5 / max(diag, 1e-6)


class ObjectTracker:
    """Keeps names such as ``dog_1`` stable between sampled frames.

    Same-class boxes are matched best-first by overlap. Sampled frames can be far apart, so
    boxes that no longer overlap still match when their centres stayed close.
    """

    def __init__(self, max_lost=5, min_iou=0.3, max_distance=0.75):
        self.active = {}  # name -> {"label", "bbox", "lost"}
        self.counts = defaultdict(int)
        self.max_lost = max_lost
        self.min_iou = min_iou
        self.max_distance = max_distance

    def update(self, detections):
        """detections: [(label, bbox)]. Returns the tracked name of each, in the same order."""
        candidates = []
        for d, (label, bbox) in enumerate(detections):
            for name, obj in self.active.items():
                if obj["label"] != label:
                    continue
                iou, distance = compute_iou(bbox, obj["bbox"]), _center_distance(bbox, obj["bbox"])
                if iou >= self.min_iou:
                    candidates.append((1.0 + iou, d, name))
                elif distance <= self.max_distance:
                    candidates.append((1.0 - distance, d, name))

        names, used = {}, set()
        for _, d, name in sorted(candidates, reverse=True):
            if d not in names and name not in used:
                names[d] = name
                used.add(name)

        for name in list(self.active):
            if name not in used:
                self.active[name]["lost"] += 1
                if self.active[name]["lost"] > self.max_lost:
                    del self.active[name]

        for d, (label, bbox) in enumerate(detections):
            if d not in names:
                self.counts[label] += 1
                names[d] = f"{label}_{self.counts[label]}"
            self.active[names[d]] = {"label": label, "bbox": bbox, "lost": 0}
        return [names[d] for d in range(len(detections))]
