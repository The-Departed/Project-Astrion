# WordNet Knowledge Graph Pipeline

## PHASE I: Ingestion & Structure
*This phase handles the raw extraction of data and the initial construction of the graph structure.*

### 2. WordNet Loading Module
**File:** `wordnet_loader.py`
- **Core Task:** Load WordNet synsets and extract key attributes:
  - Synset lemma names
  - Gloss / Definition
  - Relations: Hypernyms, Hyponyms, Meronyms, Holonyms
- **Node Identity:** Represent each synset as a node with a unique ID (e.g., `wn:00001740-n`).

### 3. Parse & Normalize (Triple Builder)
**File:** `triple_builder.py`
- **Core Task:** Convert synsets into the common triple format.
  - Example: `(synset_id, "IsA", hypernym_id)`
  - Example: `(synset_id, "HasPart", meronym_id)`
- **Schema:** `subject | predicate | object | source | confidence | metadata_json`
- **Output:** `data/processed/triples_wordnet.tsv`

### 4. Predicate & Type Mapping
**File:** `predicate_mapper.py`
- **Core Task:** Map WordNet-specific relations to global graph predicates using a stored dictionary.
> **Mapping Rules:**
> - Hypernym → **IsA**
> - Hyponym → **IsA** (inverse) or **ChildOf**
> - Meronym → **PartOf**
> - Holonym → **PartOf** (inverse)

---

## PHASE II: Refinement & Enrichment
*This phase cleans the data, merges duplicates, and prepares textual data for embedding.*

### 5. Entity Resolution & Canonicalization
**File:** `entity_resolution.py`
- **Core Task:** Merge synsets that share identical lemma groups (e.g., *sofa* vs. *couch*).
- **Processing:** Lowercase, lemmatize, and remove punctuation.
- **Data Maintenance:**
  - `canonical_id`
  - `aliases`
  - `merge_history`
- **Output:** `data/processed/nodes_canonicalized.tsv`

### 6. Description Enrichment
**File:** `enricher.py`
- **Core Task:** Enrich canonical nodes with detailed textual descriptions.
- **Action:** Add gloss/definition and create a **combined textual field** (optimized for the embedding step).

### 9. Provenance & Metadata
**File:** `provenance.py`
- **Core Task:** Attach tracking data to every triple.
- **Fields Added:**
  - `source = "wordnet"`
  - `extraction_method = "nltk.wordnet"`
  - `timestamp`
  - `version`
- **Action:** Merge this metadata into the primary TSV.

---

## PHASE III: Vectorization & Access
*This phase converts text to math (vectors) and builds the search engine.*

### 7. Embedding Generator
**File:** `embedder.py`
- **Model:** `SentenceTransformer('all-mpnet-base-v2')`
- **Core Task:** Generate vector embeddings for every canonical node based on the enriched text field.
- **Output:** `data/processed/embeddings/node_embeddings.npy`

### 8. Indexing & Fast Lookup
**File:** `indexer.py`
- **Core Task:** Build a FAISS index (Flat or IVF) for high-speed retrieval.
- **Storage:** `data/processed/embeddings/faiss_index.bin`
- **API Functions:**
  1. `search_by_text(query: str)` → Returns top-k nodes (uses SBERT to embed query first).
  2. `search_by_embedding(embedding)` → Returns nearest neighbors.

---

## PHASE IV: Deployment
*This phase exports the graph for external usage.*

### 10. Export Formats
**File:** `exporter.py`
- **Core Task:** Export the final graph into standard formats and provide loader utilities for downstream tasks.
- **Supported Formats:**
  - **TSV Triples** (Primary)
  - **JSON-LD** (Web semantic standard)
  - **Parquet** (Efficient binary storage)
