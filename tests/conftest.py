"""Shared fixtures. The tests need no Neo4j, Gemini key, YOLO weights or network.

Set NEO4J_TEST_URI to a disposable Neo4j instance to also run the integration tests.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src" / "scene-graph" / "scene-graph-construction"):
    sys.path.insert(0, str(path))


class FakeCSKG:
    """In-memory stand-in for CSKGClient: facts are (label, predicate, object, confidence)."""

    def __init__(self, facts=(), connected=True):
        self.facts, self.connected = list(facts), connected

    def find_nodes_by_label(self, label):
        from src.core.labels import base_label

        name = base_label(label)
        return [name] if any(name in (s, o) for s, _, o, _ in self.facts) else []

    def relations_from(self, label, predicates):
        from src.core.labels import base_label

        return [{"predicate": p, "object": o, "confidence": c, "source": "test"}
                for s, p, o, c in self.facts if s == base_label(label) and p in predicates]

    def are_related(self, subject, obj, predicates):
        from src.core.labels import base_label

        pair = {base_label(subject), base_label(obj)}
        return any({s, o} == pair and p in predicates for s, p, o, _ in self.facts)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def no_embedding_model(monkeypatch):
    """Keeps tests offline and fast; ranking then falls back to the stored confidence."""
    monkeypatch.setattr("src.enrichment.base.get_encoder", lambda: None)
    monkeypatch.setattr("src.refinement.semantic_validator.get_encoder", lambda: None)


@pytest.fixture
def cskg():
    return FakeCSKG


def triplet(subject, predicate, obj, box_s, box_o, confidence=0.8):
    return {"subject": subject, "predicate": predicate, "object": obj,
            "bbox_subject": box_s, "bbox_object": box_o, "confidence": confidence}


def detections(**boxes):
    from detector import Detection

    return [Detection(label=name, bbox=box, score=0.9) for name, box in boxes.items()]


@pytest.fixture
def scene_file(tmp_path):
    def write(triplets, events=()):
        path = tmp_path / "scene.json"
        path.write_text(json.dumps({"triplets": triplets, "events": list(events)}))
        return str(path)
    return write
