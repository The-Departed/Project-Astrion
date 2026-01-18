# Knowledge Graph Builder - Architecture Diagram

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    KNOWLEDGE GRAPH BUILDER                           │
│                     WordNet → CSKG Pipeline                          │
└─────────────────────────────────────────────────────────────────────┘

                              ┌─────────────┐
                              │   NLTK      │
                              │  WordNet    │
                              │  Corpus     │
                              └──────┬──────┘
                                     │
                      ┌──────────────▼──────────────┐
                      │   STAGE 1: Data Loading     │
                      │  wordnet_loader.py          │
                      │  - Download WordNet         │
                      │  - Extract synsets          │
                      │  - Parse relations          │
                      └──────────────┬──────────────┘
                                     │ 117,659 synsets
                                     │
                      ┌──────────────▼──────────────┐
                      │  STAGE 2: Triple Building   │
                      │  triple_builder.py          │
                      │  - Convert to triples       │
                      │  - Extract relations        │
                      │  - Add provenance           │
                      └──────────────┬──────────────┘
                                     │ 530,000+ triples
                                     │
              ┌──────────────────────┼──────────────────────┐
              │                      │                      │
   ┌──────────▼──────────┐ ┌────────▼────────┐ ┌─────────▼────────┐
   │  normalizer.py      │ │ predicate_      │ │ entity_          │
   │  - Text cleaning    │ │ mapper.py       │ │ resolution.py    │
   │  - Lemmatization    │ │ - Schema align  │ │ - Canonicalize   │
   │  - Tokenization     │ │ - Map relations │ │ - Merge synsets  │
   └──────────┬──────────┘ └────────┬────────┘ └─────────┬────────┘
              │                      │                      │
              └──────────────────────┼──────────────────────┘
                                     │
                      ┌──────────────▼──────────────┐
                      │ STAGE 3: Canonicalization   │
                      │  - Create canonical nodes   │
                      │  - Resolve entities         │
                      │  - Maintain aliases         │
                      └──────────────┬──────────────┘
                                     │ 82,000 canonical nodes
                                     │
                      ┌──────────────▼──────────────┐
                      │   STAGE 4: Enrichment       │
                      │   enricher.py               │
                      │   - Map to canonical IDs    │
                      │   - Add descriptions        │
                      │   - Generate node texts     │
                      └──────────────┬──────────────┘
                                     │
                      ┌──────────────▼──────────────┐
                      │  STAGE 5: Embeddings        │
                      │  embedder.py                │
                      │  ┌────────────────────────┐ │
                      │  │ Sentence-Transformers  │ │
                      │  │   (SBERT Model)        │ │
                      │  │  all-mpnet-base-v2     │ │
                      │  └────────────────────────┘ │
                      │  - Generate 768-dim vectors │
                      └──────────────┬──────────────┘
                                     │ 82,000 embeddings
                                     │
                      ┌──────────────▼──────────────┐
                      │    STAGE 6: Indexing        │
                      │    indexer.py               │
                      │  ┌────────────────────────┐ │
                      │  │      FAISS Index       │ │
                      │  │   (Flat/IVF Index)     │ │
                      │  └────────────────────────┘ │
                      │  - Fast similarity search   │
                      │  - Cosine similarity        │
                      └──────────────┬──────────────┘
                                     │
              ┌──────────────────────┼──────────────────────┐
              │                      │                      │
   ┌──────────▼──────────┐ ┌────────▼────────┐ ┌─────────▼────────┐
   │   STAGE 7: Export   │ │ STAGE 8: Viz    │ │   provenance.py  │
   │   exporter.py       │ │ visualizer.py   │ │   - Metadata     │
   │   - TSV             │ │ - PyVis         │ │   - Lineage      │
   │   - JSON-LD         │ │ - NetworkX      │ │   - Quality      │
   │   - Parquet         │ │ - Matplotlib    │ │   - Metrics      │
   │   - JSON            │ │ - Subgraphs     │ │                  │
   └─────────────────────┘ └─────────────────┘ └──────────────────┘

                              ┌─────────────┐
                              │   OUTPUTS   │
                              └─────────────┘
                    ┌────────────────┴────────────────┐
                    │                                 │
         ┌──────────▼─────────┐          ┌───────────▼──────────┐
         │  Data Products     │          │   Access Layers      │
         │  ================  │          │  ==================  │
         │  • Triples TSV     │          │  • Python API        │
         │  • Nodes TSV       │          │  • Text Search       │
         │  • Embeddings      │          │  • Similarity Search │
         │  • FAISS Index     │          │  • Subgraph Queries  │
         │  • JSON-LD         │          │  • Jupyter Notebook  │
         │  • Parquet         │          │  • Visualizations    │
         └────────────────────┘          └──────────────────────┘
```

## 🔄 Data Flow Detail

```
Raw WordNet
    │
    ├─→ Synsets: {id, lemmas, definition, pos, examples}
    │
    ├─→ Relations: {hypernym, hyponym, meronym, holonym, similar, also_see}
    │
    ▼
Raw Triples: [subject, predicate, object, source, confidence, metadata]
    │
    ├─→ Normalization: lowercase, lemmatization, token extraction
    │
    ├─→ Predicate Mapping: hypernym→IsA, meronym→PartOf
    │
    ├─→ Entity Resolution: merge synonyms, create canonical IDs
    │
    ▼
Canonical Graph: [canonical_subject, canonical_predicate, canonical_object]
    │
    ├─→ Node Texts: "lemma - aliases - definition (pos)"
    │
    ├─→ SBERT Encoding: 768-dimensional embeddings
    │
    ├─→ FAISS Indexing: normalized vectors, inner product similarity
    │
    ▼
Queryable Knowledge Graph
```

## 🏗️ Module Dependency Graph

```
config.py
    ├─→ wordnet_loader.py
    │       ├─→ triple_builder.py
    │       │       └─→ enricher.py
    │       │
    │       └─→ entity_resolution.py
    │               └─→ enricher.py
    │
    ├─→ normalizer.py
    │       ├─→ entity_resolution.py
    │       └─→ predicate_mapper.py
    │
    ├─→ embedder.py
    │       └─→ indexer.py
    │
    ├─→ provenance.py
    │
    ├─→ exporter.py
    │
    └─→ visualizer.py

run_pipeline.py
    └─→ Orchestrates all modules in sequence
```

## 📦 Component Layers

```
┌─────────────────────────────────────────────────────────┐
│                   Application Layer                      │
│  run_pipeline.py, notebooks/exploration.ipynb           │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                   Service Layer                          │
│  indexer.py (search), visualizer.py (graphs)            │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                  Processing Layer                        │
│  enricher.py, embedder.py, entity_resolution.py         │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                   Transform Layer                        │
│  triple_builder.py, normalizer.py, predicate_mapper.py  │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                    Data Layer                            │
│  wordnet_loader.py, exporter.py, provenance.py          │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                 Foundation Layer                         │
│  config.py (paths, settings, constants)                 │
└──────────────────────────────────────────────────────────┘
```

## 🎯 Key Design Patterns

### 1. Pipeline Pattern

- Sequential stages with clear inputs/outputs
- Each stage independently testable
- Metrics and provenance tracking

### 2. Builder Pattern

- `TripleBuilder` - constructs triples from synsets
- `NodeTextGenerator` - builds node descriptions
- `KGIndexer` - creates searchable index

### 3. Strategy Pattern

- `PredicateMapper` - pluggable mapping strategies
- `TextNormalizer` - configurable normalization
- `KGExporter` - multiple export formats

### 4. Factory Pattern

- `ProvenanceTracker.create_record()` - metadata generation
- `NodeEmbedder.embed_nodes()` - batch processing

## 🔌 Extension Points

```
┌─────────────────────────────────────────────────────────┐
│                  Extension Points                        │
├─────────────────────────────────────────────────────────┤
│  1. New Data Sources                                    │
│     └─→ Implement loader following wordnet_loader.py   │
│                                                         │
│  2. Custom Predicates                                   │
│     └─→ Add to PREDICATE_MAPPING in config.py          │
│                                                         │
│  3. Alternative Embeddings                              │
│     └─→ Extend NodeEmbedder with new model             │
│                                                         │
│  4. Export Formats                                      │
│     └─→ Add methods to KGExporter                       │
│                                                         │
│  5. Visualization Types                                 │
│     └─→ Add methods to GraphVisualizer                  │
└─────────────────────────────────────────────────────────┘
```

## 📈 Scalability Considerations

### Current Capacity

- **Nodes**: ~82,000 (WordNet)
- **Triples**: ~530,000
- **Embeddings**: 768-dim × 82,000 = ~250MB
- **Index**: FAISS Flat = ~250MB

### Scaling Strategy

```
Small Scale (current)
  └─→ FAISS Flat Index (exact search)

Medium Scale (100k-1M nodes)
  └─→ FAISS IVF Index (approximate search)

Large Scale (1M+ nodes)
  └─→ FAISS IVF-PQ Index (compressed)
  └─→ Sharded indices
  └─→ Distributed search
```

## 🔒 Quality Assurance

```
Quality Metrics
    ├─→ Input/Output counts per stage
    ├─→ Retention rates (after filtering)
    ├─→ Processing duration
    └─→ Confidence scores

Provenance Tracking
    ├─→ Source attribution
    ├─→ Extraction method
    ├─→ Timestamps
    └─→ Pipeline version

Validation
    ├─→ Schema validation
    ├─→ Data integrity checks
    └─→ Coverage metrics
```

---

This architecture is designed to be modular, extensible, and production-ready for Stage 1 (WordNet). Future stages will integrate additional knowledge sources while maintaining the same infrastructure.
