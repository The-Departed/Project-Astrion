"""
Predicate validation using Neo4j CSKG.
"""

from typing import Optional, List, Dict
from neo4j import GraphDatabase
import os
from .refinement_config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

class PredicateValidator:
    """
    Connects to Neo4j to validate if a predicate is plausible between two concepts.
    """

    def __init__(self, uri: str = NEO4J_URI, user: str = NEO4J_USER, password: str = NEO4J_PASSWORD):
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password))
            # Test connection
            self.driver.verify_connectivity()
            self.connected = True
        except Exception as e:
            print(f"Warning: Could not connect to Neo4j. Predicate validation disabled. Error: {e}")
            self.connected = False
            self.driver = None

    def close(self):
        if self.driver:
            self.driver.close()

    def is_plausible(self, subject: str, predicate: str, obj: str) -> bool:
        """
        Queries Neo4j to check if the relationship is documented in the CSKG.
        """
        if not self.connected:
            return True

        # Skip Neo4j checks for purely visual/spatial predicates 
        # (they won't be in a common sense graph)
        visual_preds = ["overlapping", "inside", "on", "under", "left_of", "right_of", "near", "exists_in"]
        if any(v in predicate.lower() for v in visual_preds):
            return True

        # Normalize common visual predicates to CSKG predicates
        # ConceptNet uses AtLocation, RelatedTo, PartOf, etc.
        # WordNet uses hypernyms, etc.
        search_preds = [predicate, "RelatedTo", "AtLocation", "UsedFor"]
        if "on" in predicate.lower() or "at" in predicate.lower():
            search_preds.append("AtLocation")

        # Query to find nodes AND checking if they have ANY path
        # We check locally if the nodes even exist.
        check_nodes_query = """
        MATCH (n:Entity) 
        WHERE toLower(n.id) CONTAINS toLower($label) OR toLower(n.aliases) CONTAINS toLower($label)
        RETURN count(n) > 0 as exists
        """
        
        try:
            with self.driver.session() as session:
                # Check if subject and object exist in our knowledge base
                s_exists = session.run(check_nodes_query, label=subject).single()["exists"]
                o_exists = session.run(check_nodes_query, label=obj).single()["exists"]
                
                # If we don't know about these concepts, be conservative and keep the triplet
                if not s_exists or not o_exists:
                    return True
                
                # Now check for relationship
                rel_query = """
                MATCH (s:Entity) WHERE toLower(s.id) CONTAINS toLower($subj) OR toLower(s.aliases) CONTAINS toLower($subj)
                MATCH (o:Entity) WHERE toLower(o.id) CONTAINS toLower($obj) OR toLower(o.aliases) CONTAINS toLower($obj)
                MATCH (s)-[r]->(o)
                WHERE ANY(p IN $preds WHERE toLower(type(r)) CONTAINS toLower(p))
                RETURN count(r) > 0 as exists
                """
                
                result = session.run(rel_query, subj=subject, obj=obj, preds=search_preds)
                record = result.single()
                return record["exists"] if record else False

        except Exception as e:
            print(f"Error querying Neo4j: {e}")
            return True
