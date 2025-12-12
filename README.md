# Knowledge Graph Builder - WordNet Edition

A modular, scalable pipeline for constructing a WordNet-based Knowledge Graph with canonicalization, enrichment, embeddings, and fast indexing.

## 🎯 Project Overview

This is **Stage 1** of a larger neuro-symbolic video reasoning system. It builds the infrastructure for Knowledge Graph construction using WordNet as the initial source, with plans to integrate FrameNet, ConceptNet, Atomic, Wikidata, and Visual Genome.

## 📁 Project Structure

```
knowledge-graph-builder/
├── data/
│   ├── raw/
│   │   └── wordnet/                    # Raw WordNet data (downloaded via NLTK)
│   └── processed/
│       ├── triples_wordnet.tsv         # Raw WordNet triples
│       ├── nodes_canonicalized.tsv     # Canonicalized node definitions
│       ├── triples_enriched.tsv        # Enriched triples with metadata
│       └── embeddings/
│           ├── node_embeddings.npy     # SBERT embeddings for nodes
│           └── faiss_index.bin         # FAISS index for fast retrieval
├── src/
│   ├── config.py                       # Configuration and paths
│   ├── wordnet_loader.py               # WordNet data loader
│   ├── triple_builder.py               # Triple generation from synsets
│   ├── normalizer.py                   # Text normalization utilities
│   ├── predicate_mapper.py             # Schema alignment for predicates
│   ├── entity_resolution.py            # Entity canonicalization
│   ├── enricher.py                     # Triple enrichment with descriptions
│   ├── embedder.py                     # Embedding generation with SBERT
│   ├── indexer.py                      # FAISS indexing and search
│   ├── provenance.py                   # Metadata and provenance tracking
│   ├── exporter.py                     # Multi-format export utilities
│   └── visualizer.py                   # Graph visualization
├── notebooks/
│   └── exploration.ipynb               # Interactive exploration notebook
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
└── run_pipeline.py                     # Pipeline orchestrator
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Activate (Unix/MacOS)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Pipeline

```bash
python run_pipeline.py
```

This will:

- Download WordNet via NLTK
- Extract synsets and relations
- Build raw triples
- Canonicalize nodes
- Enrich triples with descriptions
- Generate SBERT embeddings
- Build FAISS index
- Export in multiple formats
- Generate visualization examples

## 🔧 Pipeline Stages

### Stage 1: WordNet Loading

- Downloads WordNet corpus via NLTK
- Extracts synsets with lemmas, glosses, and relations
- Generates unique IDs for each synset

### Stage 2: Triple Building

- Converts synset relations to standardized triples
- Supported relations: hypernym, hyponym, meronym, holonym
- Output format: TSV with subject, predicate, object columns

### Stage 3: Predicate Mapping

- Maps WordNet relations to canonical predicates:
  - hypernym → IsA
  - hyponym → ChildOf
  - meronym → PartOf
  - holonym → HasPart

### Stage 4: Entity Resolution & Canonicalization

- Merges synonymous synsets
- Normalizes text (lowercase, lemmatization)
- Maintains aliases and merge history

### Stage 5: Enrichment

- Adds textual descriptions (glosses) to nodes
- Creates combined text fields for embedding generation

### Stage 6: Embedding Generation

- Uses SBERT (all-mpnet-base-v2)
- Generates dense vector representations
- Saves embeddings as NumPy arrays

### Stage 7: Indexing

- Builds FAISS index for fast similarity search
- Supports text queries and embedding-based lookups
- Provides top-k nearest neighbor retrieval

### Stage 8: Provenance & Metadata

- Tracks source information
- Records extraction methods
- Timestamps and versioning

### Stage 9: Export

- TSV (primary format)
- JSON-LD (semantic web compatibility)
- Parquet (efficient storage)

### Stage 10: Visualization

- Interactive HTML graphs with PyVis
- Concept neighborhood exploration
- Subgraph visualization

## 📊 Data Formats

### Triple Format (TSV)

```
subject    predicate    object    source    confidence    metadata_json
wn:dog.n.01    IsA    wn:canine.n.01    wordnet    1.0    {"extraction_method": "nltk.wordnet"}
```

### Canonical Node Format (TSV)

```
canonical_id    aliases    definition    merge_history
cn:dog    ["dog", "domestic_dog", "canis_familiaris"]    "a member of the genus Canis"    [...]
```

## 🔍 Usage Examples

### Search by Text

```python
from src.indexer import KGIndexer

indexer = KGIndexer()
indexer.load_index("data/processed/embeddings/faiss_index.bin")
results = indexer.search_by_text("furniture for sitting", top_k=5)
```

### Visualize Subgraph

```python
from src.visualizer import GraphVisualizer

viz = GraphVisualizer()
viz.show_subgraph("sofa", depth=2, output="sofa_graph.html")
```

### Export to JSON-LD

```python
from src.exporter import KGExporter

exporter = KGExporter()
exporter.export_jsonld("data/processed/triples_enriched.tsv", "output.jsonld")
```

## 🧪 Testing

Each module includes docstrings and type hints for maintainability. Run the pipeline with verbose logging to track progress:

```bash
python run_pipeline.py --verbose
```

## 🔮 Future Enhancements

- Integration with FrameNet, ConceptNet, Atomic
- Multi-source entity alignment
- Confidence scoring and conflict resolution
- Advanced reasoning capabilities
- Graph neural network integration

## 📝 License

This project is part of a research initiative for neuro-symbolic AI systems.

## 🤝 Contributing

This is the foundational stage. Future stages will expand the knowledge sources and reasoning capabilities.
