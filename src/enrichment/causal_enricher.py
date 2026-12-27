"""
Causal enrichment: why an action happens and what it leads to.
"""

from typing import Any, Dict, List

from src.core.labels import ACTION_PREDICATES, base_label
from .base import inferred_facts
from .cskg_client import CSKGClient

# Names as stored by the graph builder (ATOMIC's xIntent becomes HasIntent, and so on).
CAUSAL_PREDICATES = ["Causes", "HasSubevent", "Prerequisite", "MotivatedBy", "HasIntent", "Requires", "Wants"]

# Phrases to try for each action, most specific first. {o} is the object's label.
ACTION_PHRASES = {
    "sitting_on": ["sitting on a {o}", "sit on a {o}", "sitting on {o}", "sitting down", "sit down", "sitting", "sit"],
    "standing_on": ["standing on a {o}", "standing up", "standing", "stand"],
    "riding": ["riding a {o}", "ride a {o}", "riding {o}", "ride {o}", "riding", "ride"],
    "holding": ["holding a {o}", "hold a {o}", "using a {o}", "holding", "hold"],
    "wearing": ["wearing a {o}", "wear a {o}", "wearing", "wear"],
    "using": ["using a {o}", "use a {o}", "using {o}", "using", "use"],
    "looking_at": ["looking at a {o}", "looking at {o}", "looking", "look"],
}


class CausalEnricher:
    def __init__(self, client: CSKGClient):
        self.client = client

    def enrich_triplet(self, triplet: Dict[str, Any]) -> List[Dict[str, Any]]:
        predicate = triplet["predicate"]
        if predicate not in ACTION_PREDICATES:
            return []
        for phrase in ACTION_PHRASES[predicate]:
            facts = inferred_facts(self.client, phrase.format(o=base_label(triplet["object"])),
                                   CAUSAL_PREDICATES, "CSKG_Causal", subject=predicate)
            if facts:
                return facts
        return []
