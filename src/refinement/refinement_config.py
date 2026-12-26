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

# Confidence factor for an action (e.g. riding) that the CSKG has no evidence for
UNSUPPORTED_ACTION_PENALTY = 0.7

# Neo4j Settings
from src.core.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD  # noqa: E402,F401

# Refinement Mode
Mode = {
    "USE_SPATIAL": True,
    "USE_SEMANTIC": True,
    "USE_KNOWLEDGE": True
}
