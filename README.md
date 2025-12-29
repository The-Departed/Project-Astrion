# Project Astrion: Consolidated Commonsense Knowledge Graph (CSKG)

## 📌 Project Overview
**Project Astrion** is a neuro-symbolic AI initiative designed to build a unified, high-quality Commonsense Knowledge Graph (CSKG). It integrates multiple disparate knowledge sources into a single, canonicalized, and vectorized graph structure to support advanced reasoning tasks.

The core pipeline is located in the **`knowledge-graph-builder/`** directory.

## 🧠 Knowledge Sources
The system currently integrates the following foundational datasets:

1.  **WordNet** (Lexical Taxonomy)
    *   *Role*: Provides the backbone taxonomic hierarchy (`IsA`, `PartOf`).
    *   *Status*: Fully Integrated.

2.  **FrameNet** (Semantic Frames)
    *   *Role*: Defines complex semantic structures, roles, and events (`HasRole`, `EvokedBy`).
    *   *Status*: Fully Integrated.

3.  **ATOMIC** (Inferential Commonsense)
    *   *Role*: Provides if-then reasoning rules about causes, effects, and mental states (`Causes`, `HasIntent`, `Wants`).
    *   *Status*: Fully Integrated.

4.  **ConceptNet** (General Commonsense)
    *   *Role*: Large-scale general knowledge graph connecting concepts with weighted relations (`RelatedTo`, `UsedFor`).
    *   *Status*: Fully Integrated (English subset).

## 🏗️ Architecture

The pipeline follows a multi-stage process:

### Phase I: Ingestion & Normalization
*   **Loaders**: Dedicated modules (`src/loaders/`) to download and parse raw data from each source.
*   **Triple Building**: Converters to normalize source-specific data into a standard Triple format (`subject`, `predicate`, `object`, `confidence`).
*   **Predicate Mapping**: Maps varied relation strings (e.g., `hypernym`, `xIntent`, `/r/RelatedTo`) to a shared canonical vocabulary (`IsA`, `HasIntent`, `RelatedTo`).

### Phase II: Canonicalization & Enrichment
*   **Entity Resolution**: Merges synonymous nodes across sources (e.g., linking WordNet's "dog.n.01" with ConceptNet's "/c/en/dog") into **Canonical Nodes**.
*   **Enrichment**: Augments nodes with definitions and glosses from all available sources to create rich textual representations.

### Phase III: Vectorization
*   **Embeddings**: Generates 768-dimensional dense vectors for every node using `all-mpnet-base-v2` (Sentence-BERT).
*   **Indexing**: Builds a FAISS index for millisecond-latency similarity search.

### Phase IV: Deployment
*   **Export**: Outputs data in TSV, JSON-LD, and Parquet formats.
*   **Visualizations**: Generates interactive PyVis subgraphs for exploration.

## 🚀 Getting Started

Navigate to the builder directory to run the pipeline:

```bash
cd knowledge-graph-builder
python run_pipeline.py --all --verbose
```

For detailed documentation, please refer to [knowledge-graph-builder/README.md](knowledge-graph-builder/README.md).

## 🔮 Future Roadmap
*   **Sources**: Wikidata, Visual Genome, Roget's Thesaurus.
*   **Reasoning**: Graph Neural Networks (GNN) for link prediction.
*   **Validation**: Automated consistency checking and conflict resolution.
