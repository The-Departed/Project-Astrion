from collections import defaultdict


def calculate_movement(bbox1, bbox2):
    if not bbox1 or not bbox2:
        return 0.0
    c1 = ((bbox1[0] + bbox1[2]) / 2, (bbox1[1] + bbox1[3]) / 2)
    c2 = ((bbox2[0] + bbox2[2]) / 2, (bbox2[1] + bbox2[3]) / 2)
    return ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5


def _entities(graph):
    found = {}
    for t in graph:
        for role in ("subject", "object"):
            if t.get(f"bbox_{role}") and t[role] != "scene":
                found[t[role]] = t[f"bbox_{role}"]
    return found


def _relations(graph):
    found = defaultdict(set)
    for t in graph:
        if t["object"] != "scene" and t["predicate"] != "near":
            found[(t["subject"], t["object"])].add(t["predicate"])
    return found


class TemporalGraphBuilder:
    """Compares consecutive scene graphs and reports what changed, with timestamps."""

    def __init__(self, movement_threshold=20.0):
        self.movement_threshold = movement_threshold
        self._anchor = {}  # where each object was when its movement was last reported

    def build(self, prev_graph, curr_graph, time_s=0.0, first=False):
        """Returns events: {"time_s", "type", "entities", "text"}. ``first`` marks the opening frame."""
        events = []

        def add(kind, entities, text):
            events.append({"time_s": round(time_s, 2), "type": kind, "entities": entities, "text": text})

        prev, curr = _entities(prev_graph), _entities(curr_graph)
        for name, bbox in curr.items():
            if name not in prev:
                self._anchor[name] = bbox
                add("visible" if first else "appeared", [name],
                    f"{name} is visible at the start" if first else f"{name} appeared")
            else:
                # Measured from the anchor, so slow movement adds up instead of being missed.
                anchor = self._anchor.setdefault(name, prev[name])
                if calculate_movement(anchor, bbox) > self.movement_threshold:
                    self._anchor[name] = bbox
                    dx = (bbox[0] + bbox[2] - anchor[0] - anchor[2]) / 2
                    dy = (bbox[1] + bbox[3] - anchor[1] - anchor[3]) / 2
                    way = ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("down" if dy > 0 else "up")
                    add("moved", [name], f"{name} moved {way}")
        for name in prev:
            if name not in curr:
                add("disappeared", [name], f"{name} disappeared")

        before, after, reported = _relations(prev_graph), _relations(curr_graph), set()
        for pair in after:
            if pair in before and before[pair] != after[pair] and pair[::-1] not in reported:
                reported.add(pair)
                sub, obj = pair
                old, new = (" and ".join(sorted(p)) for p in (before[pair], after[pair]))
                add("relation_changed", [sub, obj], f"{sub} went from being {old} to {new} {obj}")
        return events
