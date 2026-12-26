import os
import pandas as pd
import json
from neo4j import GraphDatabase
from dotenv import load_dotenv
from tqdm import tqdm
import math

# Load environment variables
load_dotenv()

NEO4J_URL = os.getenv("NEO4J_URI") or os.getenv("NEO4J_BASE_URL", "bolt://localhost:7687")
# Note: Bolt uses 7687 usually, HTTP uses 7474. 
# Driver needs bolt/neo4j scheme.
if "7474" in NEO4J_URL:
    NEO4J_URL = NEO4J_URL.replace("http://", "bolt://").replace(":7474", ":7687")

USER = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USER_NAME", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "")

class Neo4jUploader:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        
    def close(self):
        self.driver.close()

    def create_constraints(self):
        with self.driver.session() as session:
            # Check APOC (Informational)
            try:
                result = session.run("RETURN apoc.version()").single()
                print(f"✓ APOC detected (Version: {result[0]})")
            except:
                print("ℹ APOC not detected. Using non-APOC fallback methods.")

            print("Creating constraints and indexes...")
            session.run("CREATE CONSTRAINT unique_node_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE")
            session.run("CREATE INDEX node_type_index IF NOT EXISTS FOR (n:Entity) ON (n.type)")
            print("✓ Constraints set.")

    def upload_nodes(self, file_path, batch_size=5000, limit=None):
        print(f"Uploading nodes from {file_path}...")
        df = pd.read_csv(file_path, sep='\t')
        
        if limit:
            df = df.head(limit)
            
        total = len(df)
        num_batches = math.ceil(total / batch_size)
        
        # Base query to create node and set properties
        # Labels will be added in separate passes for speed without APOC
        base_query = """
        UNWIND $batch AS row
        MERGE (n:Entity {id: row.canonical_id})
        SET n.definition = row.definition,
            n.pos_tag = row.pos_tag,
            n.aliases = row.aliases
        """
        
        with self.driver.session() as session:
            for i in tqdm(range(num_batches), desc="Nodes (Base)"):
                batch = df.iloc[i*batch_size : (i+1)*batch_size].to_dict('records')
                for record in batch:
                    if pd.isna(record['definition']): record['definition'] = ""
                    if pd.isna(record['pos_tag']): record['pos_tag'] = "unknown"
                session.run(base_query, batch=batch)
            
            # Now add labels based on type without APOC
            tags = df['pos_tag'].unique()
            for tag in tags:
                if pd.isna(tag): continue
                label = "Attribute"
                if tag == 'n': label = "Concept"
                elif tag == 'v': label = "Action"
                elif tag == 'event': label = "Event"
                elif tag == 'frame': label = "Frame"
                
                print(f"Applying label :{label} to nodes with pos_tag='{tag}'...")
                session.run(f"MATCH (n:Entity {{pos_tag: $tag}}) SET n:{label}", tag=tag)
        
        print(f"✓ Uploaded {total} nodes.")

    def upload_triples(self, file_path, batch_size=5000, limit=None):
        print(f"Uploading triples from {file_path} (optimized for no-APOC)...")
        
        # Load all triples or respect limit
        if limit:
            df = pd.read_csv(file_path, sep='\t', nrows=limit)
        else:
            df = pd.read_csv(file_path, sep='\t')

        # Group by predicate to avoid APOC.create.relationship
        predicates = df['predicate'].unique()
        
        with self.driver.session() as session:
            for pred in predicates:
                if pd.isna(pred): continue
                # Sanitize predicate for Cypher (remove special chars)
                safe_pred = "".join(c for c in pred if c.isalnum() or c=='_')
                if not safe_pred: safe_pred = "RELATED_TO"
                
                pred_df = df[df['predicate'] == pred]
                print(f"  Uploading {len(pred_df)} relationships of type :{safe_pred}...")
                
                num_batches = math.ceil(len(pred_df) / batch_size)
                query = f"""
                UNWIND $batch AS row
                MATCH (s:Entity {{id: row.subject}})
                MATCH (o:Entity {{id: row.object}})
                MERGE (s)-[r:{safe_pred}]->(o)
                SET r.source = row.source,
                    r.confidence = toFloat(row.confidence)
                """
                
                for i in tqdm(range(num_batches), desc=f" {safe_pred}"):
                    batch = pred_df.iloc[i*batch_size : (i+1)*batch_size].to_dict('records')
                    session.run(query, batch=batch)
            
        print(f"✓ Uploaded {len(df)} triples.")

if __name__ == "__main__":
    uploader = Neo4jUploader(NEO4J_URL, USER, PASSWORD)
    try:
        uploader.create_constraints()
        
        # Paths
        nodes_file = "data/processed/nodes_canonicalized.tsv"
        triples_file = "data/processed/triples_enriched.tsv"
        
        # Full dataset upload
        print("Starting FULL dataset upload. This will take time...")
        uploader.upload_nodes(nodes_file, batch_size=10000, limit=None) 
        uploader.upload_triples(triples_file, batch_size=10000, limit=None) 
        print("✓ FULL Upload complete.")
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        uploader.close()
