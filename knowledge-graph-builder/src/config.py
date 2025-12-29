"""
Configuration module for Knowledge Graph Builder.
Defines paths, constants, and configuration settings for the pipeline.
"""

from pathlib import Path
from typing import Dict, Any
import json

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = PROCESSED_DATA_DIR / "embeddings"

# WordNet specific paths
WORDNET_RAW_DIR = RAW_DATA_DIR / "wordnet"

# Output files
TRIPLES_WORDNET_FILE = PROCESSED_DATA_DIR / "triples_wordnet.tsv"
TRIPLES_FRAMENET_FILE = PROCESSED_DATA_DIR / "triples_framenet.tsv"
TRIPLES_ATOMIC_FILE = PROCESSED_DATA_DIR / "triples_atomic.tsv"
TRIPLES_CONCEPTNET_FILE = PROCESSED_DATA_DIR / "triples_conceptnet.tsv"
NODES_CANONICALIZED_FILE = PROCESSED_DATA_DIR / "nodes_canonicalized.tsv"
TRIPLES_ENRICHED_FILE = PROCESSED_DATA_DIR / "triples_enriched.tsv"
NODE_EMBEDDINGS_FILE = EMBEDDINGS_DIR / "node_embeddings.npy"
FAISS_INDEX_FILE = EMBEDDINGS_DIR / "faiss_index.bin"
NODE_ID_MAP_FILE = EMBEDDINGS_DIR / "node_id_map.json"

# Embedding configuration
EMBEDDING_MODEL = "all-mpnet-base-v2"
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_DIMENSION = 768

# FAISS configuration
FAISS_INDEX_TYPE = "Flat"  # Options: "Flat", "IVF"
FAISS_NLIST = 100  # Number of clusters for IVF

# WordNet configuration
WORDNET_VERSION = "3.0"

# Triple schema
TRIPLE_COLUMNS = [
    "subject",
    "predicate", 
    "object",
    "source",
    "confidence",
    "metadata_json"
]

# Canonical node schema
NODE_COLUMNS = [
    "canonical_id",
    "aliases",
    "definition",
    "pos_tag",
    "source_ids",
    "metadata_json"
]

# Predicate mappings (Source → Canonical)
PREDICATE_MAPPING: Dict[str, str] = {
    # WordNet
    "hypernym": "IsA",
    "hyponym": "ChildOf",
    "meronym": "PartOf",
    "holonym": "HasPart",
    "member_holonym": "HasMember",
    "member_meronym": "MemberOf",
    "part_meronym": "PartOf",
    "part_holonym": "HasPart",
    "substance_meronym": "MadeOf",
    "substance_holonym": "Contains",
    "similar_to": "SimilarTo",
    "also_see": "RelatedTo",
    "derivationally_related_form": "DerivedFrom",
    "entailment": "Entails",
    "cause": "Causes",
    "attribute": "HasAttribute",
    # FrameNet
    "HasRole": "HasRole",
    "EvokedBy": "EvokedBy",
    # ATOMIC
    "xIntent": "HasIntent",
    "xNeed": "Requires",
    "xAttr": "HasAttribute",
    "xEffect": "Causes",
    "xReact": "HasReaction",
    "xWant": "Wants",
    "oEffect": "Causes",
    "oReact": "HasReaction",
    "oWant": "Wants",
    # ConceptNet (Standard set)
    "/r/RelatedTo": "RelatedTo",
    "/r/IsA": "IsA",
    "/r/PartOf": "PartOf",
    "/r/MemberOf": "MemberOf",
    "/r/HasA": "HasA",
    "/r/UsedFor": "UsedFor",
    "/r/CapableOf": "CapableOf",
    "/r/AtLocation": "AtLocation",
    "/r/Causes": "Causes",
    "/r/HasSubevent": "HasSubevent",
    "/r/HasFirstSubevent": "HasSubevent",
    "/r/HasLastSubevent": "HasSubevent",
    "/r/HasPrerequisite": "Prerequisite",
    "/r/HasProperty": "HasProperty",
    "/r/MotivatedByGoal": "MotivatedBy",
    "/r/ObstructedBy": "ObstructedBy",
    "/r/Desires": "Wants",
    "/r/CreatedBy": "CreatedBy",
    "/r/Synonym": "Synonym",
    "/r/Antonym": "Antonym",
    "/r/DistinctFrom": "DistinctFrom",
    "/r/DerivedFrom": "DerivedFrom",
    "/r/SymbolOf": "SymbolOf",
    "/r/DefinedAs": "DefinedAs",
    "/r/MannerOf": "MannerOf",
    "/r/LocatedNear": "LocatedNear",
    "/r/HasContext": "HasContext",
    "/r/SimilarTo": "SimilarTo",
    "/r/EtymologicallyRelatedTo": "EtymologicallyRelatedTo",
    "/r/EtymologicallyDerivedFrom": "EtymologicallyDerivedFrom",
    "/r/CausesDesire": "CausesDesire",
    "/r/MadeOf": "MadeOf",
    "/r/ReceivesAction": "ReceivesAction",
    "/r/ExternalURL": "ExternalURL"
}

# Provenance information
PROVENANCE_INFO: Dict[str, Any] = {
    "source": "wordnet",
    "extraction_method": "nltk.wordnet",
    "version": WORDNET_VERSION,
    "pipeline_version": "0.1.0"
}


def ensure_directories() -> None:
    """Create all necessary directories if they don't exist."""
    directories = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EMBEDDINGS_DIR,
        WORDNET_RAW_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    
    print(f"✓ Ensured all directories exist")


def save_config(output_path: Path) -> None:
    """Save current configuration to JSON file."""
    config = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_batch_size": EMBEDDING_BATCH_SIZE,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "faiss_index_type": FAISS_INDEX_TYPE,
        "wordnet_version": WORDNET_VERSION,
        "predicate_mapping": PREDICATE_MAPPING,
        "provenance": PROVENANCE_INFO
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    
    print(f"✓ Saved configuration to {output_path}")


if __name__ == "__main__":
    ensure_directories()
    save_config(PROCESSED_DATA_DIR / "config.json")
