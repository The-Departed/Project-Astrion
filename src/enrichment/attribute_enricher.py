"""
Attribute enrichment: typical properties and materials.
"""

from typing import Any, Dict, List

from .base import inferred_facts
from .cskg_client import CSKGClient


class AttributeEnricher:
    def __init__(self, client: CSKGClient):
        self.client = client

    def enrich_label(self, label: str) -> List[Dict[str, Any]]:
        return inferred_facts(self.client, label, ["HasProperty", "MadeOf"], "CSKG_Attribute")
