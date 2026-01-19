"""
Affordance Enrichment Module.
Infers CapableOf and UsedFor relations.
"""

from typing import List, Dict, Any
from .cskg_client import CSKGClient

class AffordanceEnricher:
    """
    Enriches the graph with actions and uses related to the detected objects.
    """
    
    def __init__(self, client: CSKGClient):
        self.client = client

    def enrich_triplet(self, triplet: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Infers affordances for the subject and object.
        """
        inferred = []
        subject = triplet.get("subject")
        obj = triplet.get("object")
        
        # 1. Subject Affordances (CapableOf)
        s_nodes = self.client.find_nodes_by_label(subject)
        for s_node in s_nodes:
            actions = self.client.get_related_nodes(s_node, "CapableOf")
            for act in actions:
                inferred.append({
                    "subject": subject,
                    "predicate": "CapableOf",
                    "object": act["object"].split(":")[-1], # simplify ID to label
                    "source": "CSKG_Affordance",
                    "inferred": True,
                    "confidence": float(act["confidence"])
                })
        
        # 2. Object Affordances (UsedFor)
        o_nodes = self.client.find_nodes_by_label(obj)
        for o_node in o_nodes:
            uses = self.client.get_related_nodes(o_node, "UsedFor")
            for use in uses:
                inferred.append({
                    "subject": obj,
                    "predicate": "UsedFor",
                    "object": use["object"].split(":")[-1],
                    "source": "CSKG_Affordance",
                    "inferred": True,
                    "confidence": float(use["confidence"])
                })
                
        return inferred
