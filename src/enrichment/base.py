"""Shared selection of commonsense facts: filter, rank by relevance, limit."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence

from src.core.embeddings import get_encoder
from src.core.labels import SUPERCATEGORY_OF, base_label, concept_text
from .cskg_client import CSKGClient
from .enrichment_config import MAX_INFERRED_PER_RELATION, MIN_CONFIDENCE_SCORE


def rank_by_relevance(label: str, facts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Orders facts by how well they fit the detected object.

    A graph node merges every sense of a word ("cat" is also a whip and a jazz fan), so
    facts are compared with the label plus its COCO category, e.g. "cat, an animal".
    Without the embedding model the stored confidence decides.
    """
    encoder = get_encoder() if len(facts) > 1 else None
    if encoder is None:
        return sorted(facts, key=lambda f: -f["confidence"])
    name = base_label(label)
    category = SUPERCATEGORY_OF.get(name)
    context = f"{name}, a kind of {category}" if category and category != name else name
    vectors = encoder([context, *[f["object"] for f in facts]])
    scores = vectors[1:] @ vectors[0]
    ranked = sorted(zip(facts, scores), key=lambda item: -(item[0]["confidence"] * float(item[1])))
    return [fact for fact, _ in ranked]


def select_facts(label: str, facts: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The best few facts for each predicate."""
    name = base_label(label).lower()
    groups: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for fact in facts:
        if fact["confidence"] >= MIN_CONFIDENCE_SCORE and fact["object"] and fact["object"] != name:
            groups[fact["predicate"]].setdefault(fact["object"], fact)
    chosen: List[Dict[str, Any]] = []
    for group in groups.values():
        chosen.extend(rank_by_relevance(label, list(group.values()))[:MAX_INFERRED_PER_RELATION])
    return chosen


def inferred_facts(client: CSKGClient, label: str, predicates: Sequence[str], source: str,
                   subject: str | None = None) -> List[Dict[str, Any]]:
    """Inferred triplets about ``label``; ``subject`` names the scene node they attach to."""
    return [{
        "subject": subject or label,
        "predicate": fact["predicate"],
        "object": concept_text(fact["object"]),
        "source": source,
        "knowledge_source": fact["source"],
        "inferred": True,
        "confidence": fact["confidence"],
    } for fact in select_facts(label, client.relations_from(label, predicates))]
