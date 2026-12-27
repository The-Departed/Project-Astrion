"""
Entity Merger Module.
Merges canonical nodes that mean the same thing, on top of the lemma grouping in entity_resolution.

  cosine >= 0.88 and a shared neighbour  -> merged into one node
  cosine >= 0.70 otherwise               -> kept apart, linked by a SameAs candidate edge

Only nodes with the same part of speech are compared, and a node is merged only if it is
similar to the surviving node itself, so chains of small steps cannot join distant concepts.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import json

import numpy as np
import pandas as pd

MERGE_THRESHOLD = 0.88
SAME_AS_THRESHOLD = 0.70
NEIGHBOURS_PER_NODE = 10
MAX_ALIASES = 50


@dataclass
class MergePlan:
    merged_into: Dict[str, str] = field(default_factory=dict)
    same_as: List[Tuple[str, str, float]] = field(default_factory=list)


def _similar_pairs(vectors: np.ndarray, k: int) -> List[Tuple[int, int, float]]:
    """Pairs at or above SAME_AS_THRESHOLD among each row's k nearest rows. Rows are unit vectors."""
    k = min(k + 1, len(vectors))
    try:
        import faiss

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        scores, neighbours = index.search(vectors, k)
    except ImportError:
        scores = np.empty((len(vectors), k), dtype=np.float32)
        neighbours = np.empty((len(vectors), k), dtype=np.int64)
        for start in range(0, len(vectors), 1024):
            block = vectors[start:start + 1024] @ vectors.T
            top = np.argpartition(-block, k - 1, axis=1)[:, :k]
            neighbours[start:start + 1024] = top
            scores[start:start + 1024] = np.take_along_axis(block, top, axis=1)
    pairs = {}
    for i in range(len(vectors)):
        for j, score in zip(neighbours[i], scores[i]):
            if j >= 0 and j != i and score >= SAME_AS_THRESHOLD:
                pairs[(min(i, int(j)), max(i, int(j)))] = float(score)
    return [(i, j, score) for (i, j), score in pairs.items()]


def plan_merges(nodes_df: pd.DataFrame, triples_df: pd.DataFrame,
                embeddings: Dict[str, np.ndarray], k: int = NEIGHBOURS_PER_NODE) -> MergePlan:
    """Decides which nodes to merge. ``triples_df`` needs canonical_subject and canonical_object."""
    neighbours: Dict[str, Set[str]] = defaultdict(set)
    for s, o in zip(triples_df["canonical_subject"], triples_df["canonical_object"]):
        if s != o:
            neighbours[s].add(o)
            neighbours[o].add(s)

    plan, survivors = MergePlan(), set()
    for _, group in nodes_df.groupby("pos_tag"):
        ids = [i for i in group["canonical_id"] if i in embeddings]
        if len(ids) < 2:
            continue
        vectors = np.stack([embeddings[i] for i in ids]).astype(np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

        for i, j, score in sorted(_similar_pairs(vectors, k), key=lambda p: -p[2]):
            a, b = ids[i], ids[j]
            shared = (neighbours[a] & neighbours[b]) - {a, b}
            free = a not in plan.merged_into and b not in plan.merged_into
            if score >= MERGE_THRESHOLD and shared and free and not (a in survivors and b in survivors):
                # Keep the better connected node, or the one that already absorbed others.
                keep, drop = sorted((a, b), key=lambda n: (n not in survivors, -len(neighbours[n]), n))
                plan.merged_into[drop] = keep
                survivors.add(keep)
            else:
                plan.same_as.append((a, b, score))

    resolved = {}
    for a, b, score in plan.same_as:
        a, b = sorted((plan.merged_into.get(a, a), plan.merged_into.get(b, b)))
        if a != b:
            resolved[(a, b)] = max(score, resolved.get((a, b), 0.0))
    plan.same_as = [(a, b, score) for (a, b), score in resolved.items()]
    return plan


def apply_to_nodes(nodes_df: pd.DataFrame, plan: MergePlan) -> pd.DataFrame:
    """Drops merged nodes; the surviving node inherits their aliases and source ids."""
    nodes = nodes_df.set_index("canonical_id", drop=False)
    extra = defaultdict(lambda: {"aliases": [], "source_ids": []})
    for drop, keep in plan.merged_into.items():
        for column in ("aliases", "source_ids"):
            extra[keep][column].extend(json.loads(nodes.at[drop, column]))
    for keep, columns in extra.items():
        for column, values in columns.items():
            merged = list(dict.fromkeys(json.loads(nodes.at[keep, column]) + values))
            nodes.at[keep, column] = json.dumps(merged[:MAX_ALIASES] if column == "aliases" else merged)
    return nodes[~nodes["canonical_id"].isin(plan.merged_into)].reset_index(drop=True)


def apply_to_triples(triples_df: pd.DataFrame, plan: MergePlan) -> pd.DataFrame:
    """Rewrites merged ids, removes self-loops this creates and adds the SameAs candidates."""
    triples = triples_df.copy()
    was_loop = triples["canonical_subject"] == triples["canonical_object"]
    for column in ("canonical_subject", "canonical_object"):
        triples[column] = triples[column].map(lambda i: plan.merged_into.get(i, i))
    triples = triples[was_loop | (triples["canonical_subject"] != triples["canonical_object"])]
    if plan.same_as:
        candidates = pd.DataFrame([{
            "subject": a, "predicate": "SameAs", "object": b, "canonical_subject": a,
            "canonical_predicate": "SameAs", "canonical_object": b, "source": "entity_merger",
            "confidence": round(score, 4),
            "metadata_json": json.dumps({"candidate": True, "cosine_similarity": round(score, 4)}),
        } for a, b, score in plan.same_as])
        triples = pd.concat([triples, candidates], ignore_index=True)
    return triples.fillna({"subject_description": "", "object_description": ""}).reset_index(drop=True)
