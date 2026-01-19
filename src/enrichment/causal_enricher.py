"""
Causal Enrichment Module.
Infers event consequences using ATOMIC-style relations (Causes, xIntent, etc).
"""

from typing import List, Dict, Any
from .cskg_client import CSKGClient

class CausalEnricher:
    """
    Infers causal links for action-based predicates.
    """
    
    def __init__(self, client: CSKGClient):
        self.client = client
        # ATOMIC / CSKG causal predicates
        self.causal_preds = ["Causes", "xIntent", "xNeed", "xWant", "HasSubevent"]

    def enrich_triplet(self, triplet: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        If the predicate is an action, look for its causes or intents.
        """
        inferred = []
        predicate = triplet.get("predicate")
        
        # Check if predicate exists as an action node in CSKG
        nodes = self.client.find_nodes_by_label(predicate)
        
        for node in nodes:
            relations = self.client.query_generic_relations(node, self.causal_preds)
            for rel in relations:
                inferred.append({
                    "subject": predicate,
                    "predicate": rel["predicate"],
                    "object": rel["object"].split(":")[-1].replace("_", " "),
                    "source": "CSKG_Causal",
                    "inferred": True,
                    "confidence": float(rel["confidence"])
                })
        return inferred
