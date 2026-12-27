"""
Neo4j client for the Common-Sense Knowledge Graph (CSKG).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Sequence

from neo4j import GraphDatabase

from src.core.config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from src.core.labels import SYNONYMS, base_label, concept_text

LOGGER = logging.getLogger(__name__)

# Suffixes the graph builder adds when several senses share one lemma.
_ID_SUFFIXES = ("", "_n", "_v", "_a", "_s", "_event")


def candidate_ids(text: str) -> List[str]:
    """Every id the graph builder can give a concept: ``dog`` -> cn:dog, cn:dog_n, ..."""
    slug = re.sub(r"[^\w]", "", str(text).lower().strip().replace(" ", "_"))
    return [f"cn:{slug}{suffix}" for suffix in _ID_SUFFIXES] if slug else []


class CSKGClient:
    """Looks concepts up by exact name. Lookups are cached for the life of the client."""

    def __init__(self, uri: str = NEO4J_URI, user: str = NEO4J_USER, password: str = NEO4J_PASSWORD,
                 driver: Any = None):
        self._nodes: Dict[str, List[str]] = {}
        self._relations: Dict[tuple, List[Dict[str, Any]]] = {}
        self.driver, self.connected = driver, driver is not None
        if driver is None:
            try:
                self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5)
                self.driver.verify_connectivity()
                self.connected = True
            except Exception as error:
                LOGGER.warning("CSKG is not reachable at %s, continuing without it: %s", uri, error)
                self.close()
                self.driver = None

    def close(self) -> None:
        if self.driver:
            self.driver.close()

    def _run(self, query: str, **params) -> List[Dict[str, Any]]:
        if not self.connected:
            return []
        try:
            with self.driver.session() as session:
                return [dict(record) for record in session.run(query, **params)]
        except Exception as error:
            LOGGER.warning("CSKG query failed: %s", error)
            return []

    def find_nodes_by_label(self, label: str) -> List[str]:
        """Ids of the nodes named exactly ``label`` (or a known synonym of it)."""
        name = base_label(label).lower().replace("_", " ")
        if name not in self._nodes:
            ids: List[str] = []
            for text in [name, *SYNONYMS.get(name, [])]:
                rows = self._run("MATCH (n:Entity) WHERE n.id IN $ids RETURN n.id AS id", ids=candidate_ids(text))
                ids = [row["id"] for row in rows]
                if ids:
                    break
            if not ids:  # slower: aliases is a JSON list, so the quotes make this an exact match
                rows = self._run("MATCH (n:Entity) WHERE n.aliases CONTAINS $alias RETURN n.id AS id LIMIT 5",
                                 alias=f'"{name}"')
                ids = [row["id"] for row in rows]
            self._nodes[name] = ids
        return self._nodes[name]

    def relations_from(self, label: str, predicates: Sequence[str]) -> List[Dict[str, Any]]:
        """[{predicate, object, confidence, source}] stored for ``label``, best first."""
        key = (base_label(label).lower(), tuple(predicates))
        if key not in self._relations:
            ids = self.find_nodes_by_label(label)
            rows = self._run(
                """
                MATCH (n:Entity)-[r]->(m:Entity)
                WHERE n.id IN $ids AND type(r) IN $predicates AND n <> m
                RETURN type(r) AS predicate, m.id AS object, r.confidence AS confidence, r.source AS source
                ORDER BY confidence DESC LIMIT 200
                """, ids=ids, predicates=list(predicates)) if ids else []
            self._relations[key] = [{
                "predicate": row["predicate"],
                "object": concept_text(row["object"]),
                "confidence": 0.9 if row["confidence"] is None else float(row["confidence"]),
                "source": row.get("source") or "cskg",
            } for row in rows]
        return self._relations[key]

    def are_related(self, subject: str, obj: str, predicates: Sequence[str]) -> bool:
        """True when the graph links the two concepts directly, in either direction."""
        subs, objs = self.find_nodes_by_label(subject), self.find_nodes_by_label(obj)
        if not subs or not objs:
            return False
        rows = self._run("""
            MATCH (s:Entity)-[r]-(o:Entity)
            WHERE s.id IN $subs AND o.id IN $objs AND type(r) IN $predicates
            RETURN type(r) AS predicate LIMIT 1
            """, subs=subs, objs=objs, predicates=list(predicates))
        return bool(rows)
