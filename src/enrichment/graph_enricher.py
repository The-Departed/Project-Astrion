"""
Main Graph Enricher Module.
Orchestrates multiple enrichment strategies.
"""

import logging
from typing import Any, Dict, List, Optional

from .affordance_enricher import AffordanceEnricher
from .attribute_enricher import AttributeEnricher
from .causal_enricher import CausalEnricher
from .cskg_client import CSKGClient
from .enrichment_config import STRATEGIES
from .taxonomy_enricher import TaxonomyEnricher

LOGGER = logging.getLogger(__name__)


class GraphEnricher:
    """Expands a refined scene graph with common-sense knowledge."""

    def __init__(self, client: Optional[CSKGClient] = None):
        self._owns_client = client is None
        self.client = client or CSKGClient()
        self.per_label = [enricher for name, enricher in (
            ("AFFORDANCE", AffordanceEnricher(self.client)),
            ("TAXONOMY", TaxonomyEnricher(self.client)),
            ("ATTRIBUTE", AttributeEnricher(self.client)),
        ) if STRATEGIES[name]]
        self.causal = CausalEnricher(self.client) if STRATEGIES["CAUSAL"] else None

    def enrich(self, triplets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Returns the original triplets followed by the inferred ones."""
        if not self.client.connected:
            LOGGER.warning("Skipping enrichment: the CSKG is not reachable.")
            return list(triplets)

        inferred: List[Dict[str, Any]] = []
        labels = dict.fromkeys(n for t in triplets for n in (t["subject"], t["object"]) if n != "scene")
        for label in labels:
            for enricher in self.per_label:
                inferred.extend(enricher.enrich_label(label))
        if self.causal:
            for triplet in triplets:
                inferred.extend(self.causal.enrich_triplet(triplet))

        unique = {(f["subject"], f["predicate"], f["object"]): f for f in reversed(inferred)}
        added = list(reversed(list(unique.values())))
        LOGGER.info("Enrichment: added %d inferred facts", len(added))
        return list(triplets) + added

    def shutdown(self):
        if self._owns_client:
            self.client.close()
