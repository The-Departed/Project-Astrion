import json

import numpy as np
import pandas as pd

from src.core import labels  # noqa: F401  (makes sure the project package wins over the builder's "src")


def load_merger():
    import importlib.util
    from conftest import ROOT

    path = ROOT / "src/knowledge-graph-builder/src/entity_merger.py"
    spec = importlib.util.spec_from_file_location("entity_merger", path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["entity_merger"] = module
    spec.loader.exec_module(module)
    return module


def unit(degrees):
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))], dtype=np.float32)


def test_merge_rules():
    m = load_merger()
    ids = {"sofa": 0, "couch": 10, "settee": 12, "bench": 40, "car": 90, "sit": 1}
    nodes = pd.DataFrame([{"canonical_id": i, "aliases": json.dumps([i]), "definition": "", "source_ids": json.dumps([i]),
                           "pos_tag": "v" if i == "sit" else "n"} for i in ids])
    triples = pd.DataFrame([{"subject": s, "predicate": p, "object": o, "canonical_subject": s, "canonical_predicate": p,
                             "canonical_object": o, "source": "t", "confidence": 1.0, "metadata_json": "{}"}
                            for s, p, o in [("sofa", "IsA", "furniture"), ("couch", "IsA", "furniture"),
                                            ("sofa", "UsedFor", "rest"), ("sofa", "SimilarTo", "couch"),
                                            ("settee", "IsA", "antique")]])
    plan = m.plan_merges(nodes, triples, {i: unit(a) for i, a in ids.items()})
    # couch shares "furniture" with sofa. settee is as similar but shares nothing. sit is a verb.
    assert plan.merged_into == {"couch": "sofa"}
    linked = {(a, b) for a, b, _ in plan.same_as}
    assert ("settee", "sofa") in linked and ("bench", "sofa") in linked
    assert not any("car" in pair or "sit" in pair or "couch" in pair for pair in linked)

    merged_nodes = m.apply_to_nodes(nodes, plan)
    assert "couch" not in set(merged_nodes.canonical_id)
    assert json.loads(merged_nodes.set_index("canonical_id").at["sofa", "aliases"]) == ["sofa", "couch"]
    merged = m.apply_to_triples(triples, plan)
    assert "couch" not in set(merged.canonical_subject) | set(merged.canonical_object)
    assert not (merged.canonical_subject == merged.canonical_object).any()
    assert (merged.canonical_predicate == "SameAs").sum() == len(plan.same_as)
