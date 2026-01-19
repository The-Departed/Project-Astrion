"""
Configuration settings for the Scene Graph Enrichment module.
"""

from pathlib import Path
import os

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = BASE_DIR / "src" / "scene-graph" / "results"
INPUT_SCENE_GRAPH = RESULTS_DIR / "refined_scene_graph.json"
OUTPUT_SCENE_GRAPH = RESULTS_DIR / "enriched_scene_graph.json"

# Neo4j Settings
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://172.17.9.74:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "departed")

# Enrichment Controls
MAX_INFERRED_PER_RELATION = 3 # Limit to avoid graph explosion
MIN_CONFIDENCE_SCORE = 0.5    # Minimum confidence to add inferred relation

# Enrichment Strategy Flags
STRATEGIES = {
    "AFFORDANCE": True,
    "TAXONOMY": True,
    "CAUSAL": True,
    "ATTRIBUTE": True
}
