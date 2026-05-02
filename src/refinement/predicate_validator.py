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

    def validate_and_morph(self, subject: str, predicate: str, obj: str) -> tuple[bool, str]:
        """
        Queries Neo4j to check if the relationship is documented in the CSKG.
        If it finds the relationship, returns (True, predicate).
        If it is undocumented/absurd, auto-morphs by checking if ConceptNet knows
        a better relationship between subject and object, returning (True, new_predicate).
        If entirely disconnected, returns (False, predicate) or a generic (True, "NEAR").
        """
        if not self.connected:
            return True, predicate

        # DO NOT skip checking visual predicates anymore. 
        # The goal is to aggressively validate and morph them mathematically.
        search_preds = [predicate]
        if "on" in predicate.lower() or "at" in predicate.lower():
            search_preds.append("AtLocation")

        check_nodes_query = """
        MATCH (n:Entity) 
        WHERE toLower(n.id) CONTAINS toLower($label) OR toLower(n.aliases) CONTAINS toLower($label)
        RETURN count(n) > 0 as exists
        """
        
        try:
            with self.driver.session() as session:
                s_exists = session.run(check_nodes_query, label=subject).single()["exists"]
                o_exists = session.run(check_nodes_query, label=obj).single()["exists"]
                
                if not s_exists or not o_exists:
                    # If we don't know the concepts, be conservative and allow it through.
                    return True, predicate
                
                rel_query = """
                MATCH (s:Entity) WHERE toLower(s.id) CONTAINS toLower($subj) OR toLower(s.aliases) CONTAINS toLower($subj)
                MATCH (o:Entity) WHERE toLower(o.id) CONTAINS toLower($obj) OR toLower(o.aliases) CONTAINS toLower($obj)
                MATCH (s)-[r]->(o)
                WHERE ANY(p IN $preds WHERE toLower(type(r)) CONTAINS toLower(p))
                RETURN count(r) > 0 as exists
                """
                result = session.run(rel_query, subj=subject, obj=obj, preds=search_preds)
                record = result.single()
                
                if record and record["exists"]:
                    return True, predicate
                    
                # ---- AUTO-MORPHING FALLBACK ----
                # The predicate is considered ABSURD / HALLUCINATED. Initiate Auto-Morphing.
                fallback_query = """
                MATCH (s:Entity)-[r]->(o:Entity)
                WHERE (toLower(s.id) CONTAINS toLower($subj) OR toLower(s.aliases) CONTAINS toLower($subj))
                  AND (toLower(o.id) CONTAINS toLower($obj) OR toLower(o.aliases) CONTAINS toLower($obj))
                RETURN type(r) as morphed_relation, r.weight as weight
                ORDER BY weight DESC LIMIT 1
                """
                morph_result = session.run(fallback_query, subj=subject, obj=obj)
                morph_record = morph_result.single()
                
                if morph_record and morph_record["morphed_relation"]:
                    new_pred = morph_record["morphed_relation"]
                    print(f"    [Morph] Hallucinated '{predicate}' transformed to '{new_pred}' via CSKG!")
                    return True, new_pred
                else:
                    # CSKG literally knows nothing about how these two connect.
                    # Fallback to generic geometric proximity to prevent impossible outputs like INSIDE.
                    visual_preds = ["overlapping", "inside", "on", "under", "left_of", "right_of", "exists_in", "surrounding"]
                    if any(v in predicate.lower() for v in visual_preds):
                        print(f"    [Morph] Pruning impossible geometry '{predicate}' to 'NEAR'")
                        return True, "NEAR"
                    else:
                        # Drop the edge mathematically if it's completely alien and not spatial
                        return False, predicate

        except Exception as e:
            print(f"Error querying Neo4j: {e}")
            return True, predicate
