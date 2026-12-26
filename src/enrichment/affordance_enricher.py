"""
Affordance enrichment: what objects are used for and can do.
"""

from typing import Any, Dict, List

from src.core.labels import ANIMATE, base_label
from .base import inferred_facts
from .cskg_client import CSKGClient


class AffordanceEnricher:
    def __init__(self, client: CSKGClient):
        self.client = client

    def enrich_label(self, label: str) -> List[Dict[str, Any]]:
        predicate = "CapableOf" if base_label(label) in ANIMATE else "UsedFor"
        return inferred_facts(self.client, label, [predicate], "CSKG_Affordance")
