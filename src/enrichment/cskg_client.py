"""
Neo4j Client for CSKG queries.
"""

from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
import os
from .enrichment_config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

class CSKGClient:
    """
    Standard interface to query the Common-Sense Knowledge Graph.
    """

    def __init__(self):
        try:
            self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
            self.driver.verify_connectivity()
            self.connected = True
        except Exception as e:
            print(f"Error connecting to CSKG: {e}")
            self.connected = False
            self.driver = None

    def close(self):
        if self.driver:
            self.driver.close()

    def find_nodes_by_label(self, label: str) -> List[str]:
        """
        Finds canonical IDs of nodes matching a label (in aliases).
        """
        if not self.connected: return []
        
        query = """
        MATCH (n:Entity) 
        WHERE toLower(n.id) CONTAINS toLower($label) 
           OR toLower(n.aliases) CONTAINS toLower($label)
        RETURN n.id as id
        LIMIT 5
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, label=label)
                return [record["id"] for record in result]
        except Exception:
            return []

    def get_related_nodes(self, node_id: str, predicate: str, direction: str = "out") -> List[Dict[str, Any]]:
        """
        Retrieves nodes related via a specific predicate.
        """
        if not self.connected: return []
        
        arrow = "->(m)" if direction == "out" else "<-(m)"
        query = f"MATCH (n:Entity {{id: $node_id}})-[r:{predicate}]{arrow} RETURN m.id as id, r.confidence as conf LIMIT 5"
        
        try:
            with self.driver.session() as session:
                result = session.run(query, node_id=node_id)
                return [{"object": record["id"], "confidence": record["conf"] or 0.9} for record in result]
        except Exception:
            return []

    def query_generic_relations(self, node_id: str, predicates: List[str]) -> List[Dict[str, Any]]:
        """
        Queries for any relevant relationships from a list of predicates.
        """
        if not self.connected: return []
        
        query = """
        MATCH (n:Entity {id: $node_id})-[r]->(m)
        WHERE type(r) IN $predicates
        RETURN type(r) as predicate, m.id as object, r.confidence as conf
        LIMIT 10
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, node_id=node_id, predicates=predicates)
                return [
                    {"predicate": record["predicate"], "object": record["object"], "confidence": record["conf"] or 0.9} 
                    for record in result
                ]
        except Exception:
            return []
