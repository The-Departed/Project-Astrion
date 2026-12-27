"""
Taxonomy enrichment: parent categories (IsA).
"""

from typing import Any, Dict, List

from .base import inferred_facts
from .cskg_client import CSKGClient


class TaxonomyEnricher:
    def __init__(self, client: CSKGClient):
        self.client = client

    def enrich_label(self, label: str) -> List[Dict[str, Any]]:
        return inferred_facts(self.client, label, ["IsA"], "CSKG_Taxonomy")
