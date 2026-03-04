"""
Configuration settings for the Scene Graph Refinement module.
"""

from pathlib import Path
import os

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = BASE_DIR / "src" / "scene-graph" / "results"
INPUT_SCENE_GRAPH = RESULTS_DIR / "raw_scene_graph.json"
OUTPUT_SCENE_GRAPH = RESULTS_DIR / "refined_scene_graph.json"

# Thresholds
CONFIDENCE_THRESHOLD = 0.05
IOU_THRESHOLD = 0.8  
SEMANTIC_SIMILARITY_THRESHOLD = 0.70 # Lowered to catch "man" vs "person" types

# Neo4j Settings
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://172.17.9.74:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "departed")

# Knowledge Graph Paths (for semantic similarity via embeddings)
# Assuming embeddings are in the builder's processed data dir
KG_BUILDER_DATA = BASE_DIR / "knowledge-graph-builder" / "data" / "processed"
NODE_EMBEDDINGS_PATH = KG_BUILDER_DATA / "embeddings" / "node_embeddings.npy"
FAISS_INDEX_PATH = KG_BUILDER_DATA / "embeddings" / "faiss_index.bin"
NODE_METADATA_PATH = KG_BUILDER_DATA / "nodes_canonicalized.tsv"

# Refinement Mode
Mode = {
    "USE_SPATIAL": True,
    "USE_SEMANTIC": True,
    "USE_KNOWLEDGE": True
}
