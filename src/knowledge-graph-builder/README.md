# Knowledge Graph Builder - CSKG Edition

A modular, scalable pipeline for constructing a Consolidated Knowledge Graph (CSKG) by integrating WordNet, FrameNet, ATOMIC, and ConceptNet, featuring canonicalization, enrichment, embeddings, and fast indexing.

## 🎯 Project Overview

This is **Stage 1** of a larger neuro-symbolic video reasoning system. It builds the infrastructure for Knowledge Graph construction by merging multiple common sense knowledge sources:
*   **WordNet**: Taxonomic and lexical relations.
*   **FrameNet**: Semantic frames and roles.
*   **ATOMIC**: Commonsense reasoning (intent, effect, reaction).
*   **ConceptNet**: General commonsense knowledge (English subset).

## 📁 Project Structure

```
knowledge-graph-builder/
├── data/
│   ├── raw/
│   │   ├── wordnet/                    # Downloaded via NLTK
│   │   ├── framenet/                   # Downloaded via NLTK
│   │   ├── atomic/                     # Downloaded from AI2
│   │   └── conceptnet/                 # ConceptNet CSV (gzipped)
│   └── processed/
│       ├── triples_cskg_merged.tsv     # Merged triples from all sources
│       ├── nodes_canonicalized.tsv     # Canonicalized entity definitions
│       ├── triples_enriched.tsv        # Enriched triples with metadata
│       └── embeddings/
│           ├── node_embeddings.npy     # SBERT embeddings for nodes
│           └── faiss_index.bin         # FAISS index for fast retrieval
├── src/
│   ├── loaders/                        # Data loaders
│   │   ├── wordnet_loader.py
│   │   ├── framenet_loader.py
│   │   ├── atomic_loader.py
│   │   └── conceptnet_loader.py
│   ├── config.py                       # Configuration and paths
│   ├── triple_builder.py               # Triple generation logic
│   ├── normalizer.py                   # Text normalization
│   ├── predicate_mapper.py             # Schema alignment
│   ├── entity_resolution.py            # Global entity canonicalization
│   ├── enricher.py                     # Description generation
│   ├── embedder.py                     # SBERT embedding generation
│   ├── indexer.py                      # FAISS indexing
│   ├── provenance.py                   # Metadata tracking
│   ├── exporter.py                     # Export utilities
│   └── visualizer.py                   # PyVis visualization
├── notebooks/
│   └── exploration.ipynb               # Interactive exploration
├── requirements.txt                    # Dependencies
├── README.md                           # This file
└── run_pipeline.py                     # Main orchestrator
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Pipeline

You can run the pipeline for specific sources or all sources at once.

**Run All Sources (Recommended for full graph):**
```bash
python run_pipeline.py --all --verbose
```

**Run Single Source:**
```bash
python run_pipeline.py --source wordnet --verbose
python run_pipeline.py --source framenet --verbose
python run_pipeline.py --source atomic --verbose
python run_pipeline.py --source conceptnet --verbose
```

### 3. Pipeline Flow

1.  **Load Data**: Downloads and loads raw data from specified sources.
2.  **Build Triples**: Converts source-specific formats into standardized `Triple` objects.
3.  **Merge**: Combines triples from all active sources into a single dataset.
4.  **Entity Resolution**: Canonicalizes entities (e.g., merging synonyms, normalizing text).
5.  **Enrichment**: Adds glosses/definitions to entities.
6.  **Embeddings**: Generates dense vectors using `all-mpnet-base-v2`.
7.  **Indexing**: Builds a FAISS index for fast retrieval.
8.  **Export & Visualize**: Saves final artifacts and generates HTML graphs.

## 🔧 Supported Sources

### WordNet
*   **Relations**: Hypernym, Hyponym, Meronym, Holonym, etc.
*   **Mapping**: Mapped to `IsA`, `PartOf`, `childOf`, etc.

### FrameNet
*   **Relations**: Frames, Frame Elements (Roles), Lexical Units.
*   **Mapping**: `HasRole`, `EvokedBy`.

### ATOMIC
*   **Relations**: 9 dimensions of commonsense reasoning (e.g., `xIntent`, `xEffect`).
*   **Mapping**: `HasIntent`, `Causes`, `Wants`, `HasAttribute`, etc.

### ConceptNet
*   **Relations**: 30+ relational edges (English subset).
*   **Mapping**: `RelatedTo`, `IsA`, `UsedFor`, `CapableOf`, etc.
*   **Note**: Large dataset (1GB+ compressed), streamed during processing.

## 📊 Data Formats

### Merged Triples (TSV)
```
subject            predicate    object             source       confidence
wn:dog.n.01        IsA          wn:canine.n.01     wordnet      1.0
fn:Commerce_buy    HasRole      fn:Commerce_buy.Buyer framenet   1.0
atomic:event_hash  Causes       atomic:result_hash atomic       1.0
/c/en/dog          RelatedTo    /c/en/pet          conceptnet   1.0
```

### Canonical Nodes (TSV)
```
canonical_id       aliases                   definition
cn:dog_n           ["dog", "canis_lupus..."] "a member of the genus Canis..."
cn:buying_n        ["Commerce_buy", "buy"]   "The Buyer buys Goods from a Seller..."
```

## 🔍 Usage Examples

### Semantic Search
```python
from src.indexer import KGIndexer

indexer = KGIndexer()
indexer.load_index("data/processed/embeddings/faiss_index.bin")
# Find nodes semantically similar to query
results = indexer.search_by_text("something used for sitting", top_k=5)
```

### Visualization
```python
from src.visualizer import GraphVisualizer

viz = GraphVisualizer()
# Generate interactive graph for a node's neighborhood
viz.show_subgraph("cn:education_n", depth=2, output="education_graph.html")
```

## 🔮 Future Enhancements

- Integration with Wikidata (planned)
- Integration with Visual Genome (planned)
- Advanced conflict resolution strategies
- Graph Neural Network (GNN) training modules

## 📝 License
This project is part of a research initiative for neuro-symbolic AI systems.
