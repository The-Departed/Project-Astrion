import numpy as np

from conftest import triplet
from src.core.cskg_client import candidate_ids
from src.core.labels import base_label
from src.enrichment import base as enrichment_base
from src.enrichment.graph_enricher import GraphEnricher
from src.refinement.graph_refiner import GraphRefiner

LEFT, RIGHT = [0, 0, 100, 100], [200, 0, 300, 100]


def refine(triplets, client):
    kept, dropped = GraphRefiner(client=client).refine(triplets)
    return {(t["subject"], t["predicate"], t["object"]) for t in kept}, dropped, kept


def test_base_label():
    assert [base_label(n) for n in ("dog_1", "sports ball_12", "person")] == ["dog", "sports ball", "person"]


def test_contradicted_and_implausible_relations_are_dropped(cskg):
    kept, dropped, _ = refine([
        triplet("cat", "left_of", "dog", LEFT, RIGHT),
        triplet("cat", "right_of", "dog", LEFT, RIGHT),
        triplet("cat", "riding", "bicycle", LEFT, LEFT),
        triplet("car", "holding", "cup", LEFT, LEFT),
    ], cskg())
    assert ("cat", "left_of", "dog") in kept and ("cat", "right_of", "dog") not in kept
    reasons = " ".join(t["reason"] for t in dropped)
    assert "contradict" in reasons and "cannot be the one riding" in reasons and "not a living thing" in reasons
    assert ("bicycle", "exists_in", "scene") in kept  # the object itself is not lost


def test_missing_commonsense_support_lowers_confidence_only(cskg):
    client = cskg([("person", "CapableOf", "horse", 1.0), ("frisbee", "UsedFor", "catching", 1.0)])
    _, _, kept = refine([triplet("person_1", "riding", "horse", [0, 0, 100, 100], [0, 50, 100, 200]),
                         triplet("person_1", "holding", "frisbee", LEFT, LEFT)], client)
    by_object = {t["object"]: t for t in kept}
    assert by_object["horse"]["cskg_support"] is True and by_object["horse"]["confidence"] == 0.8
    assert by_object["frisbee"]["cskg_support"] is False and by_object["frisbee"]["confidence"] < 0.8


def test_duplicate_detection_is_removed_everywhere(cskg):
    kept, _, _ = refine([triplet("person_1", "overlapping", "person_2", LEFT, LEFT, 0.9),
                         triplet("person_1", "left_of", "dog", LEFT, RIGHT, 0.9),
                         triplet("person_2", "left_of", "dog", LEFT, RIGHT, 0.5)], cskg())
    assert kept == {("person_1", "left_of", "dog")}


def test_enrichment_uses_class_names_limits_and_thresholds(cskg):
    client = cskg([("dog", "IsA", f"kind {i}", 1.0 - i / 100) for i in range(9)]
                  + [("dog", "CapableOf", "bark", 0.9), ("dog", "CapableOf", "fly", 0.1),
                     ("dog", "UsedFor", "nothing", 1.0)])
    out = GraphEnricher(client).enrich([triplet("dog_1", "near", "dog_2", LEFT, RIGHT)])
    facts = [(t["subject"], t["predicate"], t["object"]) for t in out if t.get("inferred")]
    assert facts.count(("dog_1", "CapableOf", "bark")) == 1
    assert not any(o in ("fly", "nothing") for _, _, o in facts)
    assert [o for s, p, o in facts if s == "dog_1" and p == "IsA"] == ["kind 0", "kind 1", "kind 2"]


def test_causal_facts_for_actions_only(cskg):
    client = cskg([("sitting", "Causes", "comfort", 1.0), ("near", "Causes", "nonsense", 1.0)])
    out = GraphEnricher(client).enrich([triplet("cat", "sitting_on", "couch", LEFT, LEFT),
                                        triplet("cat", "near", "couch", LEFT, LEFT)])
    assert [(t["subject"], t["predicate"], t["object"]) for t in out[2:]] == [("sitting_on", "Causes", "comfort")]


def test_ranking_prefers_the_right_word_sense(monkeypatch):
    vectors = {"cat, a kind of animal": [1, 0], "feline": [0.9, 0.1], "whip": [0, 1]}
    monkeypatch.setattr(enrichment_base, "get_encoder", lambda: lambda texts: np.array([vectors[t] for t in texts]))
    ranked = enrichment_base.rank_by_relevance("cat_1", [{"object": "whip", "confidence": 1.0},
                                                         {"object": "feline", "confidence": 0.9}])
    assert [f["object"] for f in ranked] == ["feline", "whip"]


def test_enrichment_without_database_keeps_the_graph(cskg):
    triplets = [triplet("cat", "near", "dog", LEFT, RIGHT)]
    assert GraphEnricher(cskg(connected=False)).enrich(triplets) == triplets


def test_candidate_ids_are_exact():
    ids = candidate_ids("dining table")
    assert "cn:dining_table_n" in ids and "cn:dining_table" in ids
    assert "cn:catalog_n" not in candidate_ids("cat")
