"""
Taxonomy Enrichment Module.
Expands concepts using IsA (hypernym) hierarchies.
"""

from typing import List, Dict, Any
from .cskg_client import CSKGClient

class TaxonomyEnricher:
    """
    Adds parent category (IsA) relations to the scene graph.
    """
    
    def __init__(self, client: CSKGClient):
        self.client = client

    def enrich_label(self, label: str) -> List[Dict[str, Any]]:
        """
        Finds superclasses for a given label.
        """
        inferred = []
        nodes = self.client.find_nodes_by_label(label)
        
        for node in nodes:
            parents = self.client.get_related_nodes(node, "IsA")
            for p in parents:
                inferred.append({
                    "subject": label,
                    "predicate": "IsA",
                    "object": p["object"].split(":")[-1],
                    "source": "CSKG_Taxonomy",
                    "inferred": True,
                    "confidence": float(p["confidence"])
                })
        return inferred
