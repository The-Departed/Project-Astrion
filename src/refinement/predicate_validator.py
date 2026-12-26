"""
Predicate plausibility, using type constraints and the CSKG.
"""

from dataclasses import dataclass
from typing import Optional

from src.core.cskg_client import CSKGClient
from src.core.labels import ACTION_PREDICATES, ANIMATE, SUPERCATEGORY_OF, base_label

RELATED = ["RelatedTo", "AtLocation", "UsedFor", "CapableOf", "LocatedNear", "ReceivesAction",
           "HasA", "Wants", "PartOf", "HasPart"]
PERSON_ONLY = {"riding", "wearing", "using"}


@dataclass
class Plausibility:
    plausible: bool
    supported: Optional[bool] = None  # None: the graph could not be asked, or does not know a concept
    reason: str = ""


class PredicateValidator:
    """Checks actions. Purely spatial predicates are judged by the boxes, not by common sense."""

    def __init__(self, client: Optional[CSKGClient] = None):
        self._owns_client = client is None
        self.client = client or CSKGClient()

    def close(self):
        if self._owns_client:
            self.client.close()

    def check(self, subject: str, predicate: str, obj: str) -> Plausibility:
        if predicate not in ACTION_PREDICATES:
            return Plausibility(True)

        sub = base_label(subject)
        if sub in SUPERCATEGORY_OF:  # only judge classes whose type we know
            if predicate in PERSON_ONLY and sub != "person":
                return Plausibility(False, reason=f"a {sub} cannot be the one {predicate}")
            if sub not in ANIMATE:
                return Plausibility(False, reason=f"a {sub} is not a living thing")

        if not self.client.connected:
            return Plausibility(True)
        if not self.client.find_nodes_by_label(subject) or not self.client.find_nodes_by_label(obj):
            return Plausibility(True)
        # A commonsense graph is incomplete: a missing link is weak evidence, not a contradiction.
        return Plausibility(True, supported=self.client.are_related(subject, obj, RELATED))

    def is_plausible(self, subject: str, predicate: str, obj: str) -> bool:
        return self.check(subject, predicate, obj).plausible
