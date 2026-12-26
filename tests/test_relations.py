import random
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from conftest import detections
from geometry_relations import infer_geometric_relations
from relation_infer import LABEL_VOCAB, PREDICATE_VOCAB, RelationModel, RelationPredictor, all_pairs, label_ids
from src.core.labels import COCO_CLASSES
from src.refinement.spatial_validator import SpatialValidator


def facts(**boxes):
    objects = detections(**boxes)
    return {(objects[i].label, p, objects[j].label) for i, j, p, _ in infer_geometric_relations(objects)}


def test_actions_and_directions():
    found = facts(person=[100, 50, 300, 500], chair=[90, 250, 320, 520], book=[280, 220, 320, 260],
                  dog=[650, 310, 800, 430])
    assert {("person", "sitting_on", "chair"), ("chair", "under", "person"), ("person", "holding", "book"),
            ("person", "left_of", "dog"), ("dog", "right_of", "person")} <= found


def test_object_hidden_by_a_table_is_not_on_it():
    # Boxes from results/image_test_1.jpg: a cat on a chair, behind a table.
    found = facts(chair=[138, 90, 410, 251], cat=[185, 157, 305, 252], **{"dining table": [0, 251, 540, 360]})
    assert ("cat", "sitting_on", "chair") in found
    assert not {f for f in found if f[1] == "on"}


def test_every_geometric_relation_passes_spatial_validation():
    rng, validator = random.Random(0), SpatialValidator()
    for _ in range(3000):
        objects = []
        for _ in range(2):
            x, y = rng.uniform(0, 500), rng.uniform(0, 500)
            objects.append(SimpleNamespace(label=rng.choice(COCO_CLASSES), score=1.0,
                                           bbox=[x, y, x + rng.uniform(5, 400), y + rng.uniform(5, 400)]))
        for i, j, predicate, _ in infer_geometric_relations(objects):
            assert validator.validate_spatial_relation(predicate, objects[i].bbox, objects[j].bbox), (
                predicate, objects[i], objects[j])


def test_without_checkpoint_only_geometry_is_used(monkeypatch, tmp_path):
    monkeypatch.setattr("relation_infer.DEFAULT_CHECKPOINT", tmp_path / "none.ckpt")
    predictor = RelationPredictor(torch.device("cpu"))
    objects = detections(cat=[0, 0, 50, 50], dog=[100, 0, 150, 50])
    assert predictor.mode == "geometry"
    assert predictor.predict_relations(Image.new("RGB", (200, 100)), objects) == infer_geometric_relations(objects)
    assert predictor.predict_relations(Image.new("RGB", (200, 100)), objects[:1]) == []


def test_checkpoint_round_trip_and_vocabulary_check(tmp_path):
    model = RelationModel(hidden_dim=32)
    state = {"model": model.state_dict(), "config": model.config, "predicates": PREDICATE_VOCAB, "labels": LABEL_VOCAB}
    path = tmp_path / "model.ckpt"
    torch.save(state, path)
    predictor = RelationPredictor(torch.device("cpu"), path, min_score=0.0)
    assert predictor.mode == "neural+geometry"
    objects = detections(person=[0, 0, 50, 100], dog=[60, 50, 100, 100], car=[200, 0, 300, 80])
    relations = predictor.predict_relations(Image.new("RGB", (300, 100)), objects)
    assert set(infer_geometric_relations(objects)) <= set(relations)

    torch.save({**state, "predicates": ["on"]}, path)
    with pytest.raises(ValueError, match="vocabulary"):
        RelationPredictor(torch.device("cpu"), path)
    with pytest.raises(FileNotFoundError):
        RelationPredictor(torch.device("cpu"), tmp_path / "missing.ckpt")


def test_model_does_not_depend_on_image_scale():
    model = RelationModel(hidden_dim=32).eval()
    boxes = torch.tensor([[10., 10., 60., 90.], [50., 40., 120., 100.]])
    sub, obj = all_pairs(2)
    labels = label_ids(["person", "bicycle"])
    with torch.no_grad():
        small, large = (model(labels, boxes * k, (200 * k, 100 * k), sub, obj) for k in (1, 3))
    assert torch.allclose(small, large, atol=1e-4)
