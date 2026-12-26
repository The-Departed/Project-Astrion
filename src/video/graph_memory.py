class GraphMemory:
    """Collects the per-frame scene graphs of a clip and merges them into one graph.

    A relation seen in several frames becomes one triplet that records when it was first
    and last seen and in how many frames.
    """

    def __init__(self, window_size=None):
        self.graphs = []  # [{"time_s", "triplets", "events"}]
        self.window_size = window_size  # None keeps the whole clip

    def add_graph(self, triplets, events, time_s):
        self.graphs.append({"time_s": round(time_s, 2), "triplets": triplets, "events": events})
        if self.window_size and len(self.graphs) > self.window_size:
            self.graphs.pop(0)

    def events(self):
        """All events in chronological order."""
        return [e for g in self.graphs for e in g["events"]]

    def merged_triplets(self):
        merged = {}
        for g in self.graphs:
            for t in g["triplets"]:
                key = (t["subject"], t["predicate"], t["object"])
                old = merged.get(key)
                merged[key] = {
                    **t,
                    "confidence": max(t["confidence"], old["confidence"]) if old else t["confidence"],
                    "first_seen_s": old["first_seen_s"] if old else g["time_s"],
                    "last_seen_s": g["time_s"],
                    "frames_seen": (old["frames_seen"] if old else 0) + 1,
                }
        return list(merged.values())

    def get_temporal_context_summary(self):
        """Readable event lines in the order they happened."""
        return [f"{e['time_s']:.1f}s: {e['text']}" for e in self.events()]
