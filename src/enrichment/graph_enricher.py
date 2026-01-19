"""
Main Graph Enricher Module.
Orchestrates multiple enrichment strategies.
"""

from typing import List, Dict, Any, Set
from .enrichment_config import STRATEGIES, MAX_INFERRED_PER_RELATION
from .cskg_client import CSKGClient
from .affordance_enricher import AffordanceEnricher
from .taxonomy_enricher import TaxonomyEnricher
from .causal_enricher import CausalEnricher

class GraphEnricher:
    """
    Expands a refined scene graph with additional common-sense knowledge.
    """
    
    def __init__(self):
        self.client = CSKGClient()
        self.affordance = AffordanceEnricher(self.client)
        self.taxonomy = TaxonomyEnricher(self.client)
        self.causal = CausalEnricher(self.client)
        
    def enrich(self, triplets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Processes each triplet and adds knowledge-based expansion.
        """
        if not self.client.connected:
            print("Warning: Skipping enrichment due to Neo4j connection failure.")
            return triplets

        all_triplets = list(triplets) # Keep original
        new_inferred = []
        
        # Track unique inferred triplets to avoid duplicates
        seen_inferred: Set[str] = set()
        
        print(f"Enriching {len(triplets)} triplets...")
        
        for tri in triplets:
            subj = tri.get("subject")
            pred = tri.get("predicate")
            obj = tri.get("object")
            
            inf_for_this_tri: List[Dict[str, Any]] = []
            
            # 1. Affordance
            if STRATEGIES["AFFORDANCE"]:
                inf_for_this_tri.extend(self.affordance.enrich_triplet(tri))
                
            # 2. Taxonomy (for both subject and object)
            if STRATEGIES["TAXONOMY"]:
                inf_for_this_tri.extend(self.taxonomy.enrich_label(subj))
                inf_for_this_tri.extend(self.taxonomy.enrich_label(obj))
                
            # 3. Causal
            if STRATEGIES["CAUSAL"]:
                inf_for_this_tri.extend(self.causal.enrich_triplet(tri))

            # Deduplication and Limiting
            for item in inf_for_this_tri:
                key = f"{item['subject']}_{item['predicate']}_{item['object']}"
                if key not in seen_inferred:
                    seen_inferred.add(key)
                    new_inferred.append(item)
                    
        print(f"✓ Enrichment complete. Added {len(new_inferred)} inferred relations.")
        return all_triplets + new_inferred

    def shutdown(self):
        self.client.close()
