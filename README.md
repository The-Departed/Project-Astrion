# Project Astrion: Neuro-Symbolic Vision & Commonsense Reasoning

## 📌 Project Overview
**Project Astrion** is a neuro-symbolic AI initiative designed to build a unified, high-quality Commonsense Knowledge Graph (CSKG) and leverage it for advanced visual reasoning. It bridges the gap between raw computer vision detections and human-like common sense by integrating multiple knowledge sources into a canonicalized, vectorized graph structure.

## 🧠 Knowledge Sources
The system integrates several foundational datasets into a unified Neo4j database:
*   **WordNet**: Backbone taxonomic hierarchy (`IsA`, `PartOf`).
*   **FrameNet**: Semantic frames and event structures.
*   **ATOMIC**: Inferential commonsense (causes, effects, and intent).
*   **ConceptNet**: Large-scale general knowledge weighted relations.

---

## 🏗️ Architecture

The project is divided into two major components:

### Phase I: Knowledge Graph Builder
Located in `knowledge-graph-builder/`, this module constructs the CSKG.
*   **Ingestion**: Normalizes varied sources into a standard Triple format.
*   **Canonicalization**: Resolves entities across sources into single Canonical Nodes.
*   **Vectorization**: Generates 768-d embeddings (`SBERT`) and `FAISS` indices for similarity search.
*   **Neo4j Integration**: Pushes processed data to a remote graph database for symbolic querying.

### Phase II: Neuro-Symbolic Vision Pipeline
Located in `src/`, this pipeline processes images to extract high-level semantic meaning.

1.  **Scene Graph Construction** (`src/scene-graph/`):
    *   Uses a trained **Faster R-CNN** (ResNet-50) to detect objects.
    *   Infers spatial relationships (e.g., `on`, `inside`, `right_of`).
    *   Output: `raw_scene_graph.json`

2.  **Scene Graph Refinement** (`src/refinement/`):
    *   Applies symbolic filters using CSKG knowledge.
    *   Validates spatial plausibility and removes semantic redundancies (e.g., "man" vs "person" overlap).
    *   Output: `refined_scene_graph.json`

3.  **Scene Graph Enrichment** (`src/enrichment/`):
    *   Queries **Neo4j** to expand the graph with external knowledge.
    *   Adds **affordances** (*UsedFor*), **taxonomies** (*IsA*), and **causal consequences** (*Causes*).
    *   Output: `enriched_scene_graph.json`

### Phase III: Neural Text-to-Speech (TTS) System
Located in `src/speech/`, this module implements a complete TTS pipeline trained from scratch.

1.  **Text Frontend** (`src/speech/text_frontend.py`):
    *   Normalizes raw text using NVIDIA English Cleaners
    *   Expands abbreviations, numbers, punctuation
    *   Standardizes format for neural models

2.  **Acoustic Model - Tacotron 2** (`src/speech/acoustic.py`):
    *   Attention-based sequence-to-sequence model
    *   Converts phonemes to mel spectrograms autoregressively
    *   Input: Phoneme sequences | Output: Mel spectrograms [batch, T_mel, 80]
    *   Trained from scratch on LJSpeech dataset

3.  **Vocoder - WaveGlow** (`src/speech/vocoder.py`):
    *   Flow-based neural vocoder
    *   Converts mel spectrograms to audio waveforms
    *   Uses invertible transformations and Gaussian sampling
    *   Trained from scratch on LJSpeech dataset (22.5 kHz)

**Training & Inference**:
*   Full training infrastructure with checkpointing and monitoring
*   TensorBoard integration for real-time training visualization
*   Dataset utilities for LJSpeech validation and preprocessing
*   Complete example scripts for training and inference
*   Interactive demo and command-line interfaces

---

## 🚀 Getting Started

### Prerequisites
*   Python 3.13+
*   Neo4j Database (Remote or Local)
*   Faster R-CNN Weights (`faster_rcnn_baseline.pth`)

### Running the Integration Pipeline
To run the full end-to-end pipeline (Construction → Refinement → Enrichment) on a test image, use the integration test script. 

The script provides an **interactive command-line interface** to pick an image from the project if one isn't provided.

**Standard Command:**
```powershell
& "C:/Users/Pranesh L/AppData/Local/Programs/Python/Python313/python.exe" tests/test_enrichment_pipeline.py
```

**With specific image path:**
```powershell
& "C:/Users/Pranesh L/AppData/Local/Programs/Python/Python313/python.exe" tests/test_enrichment_pipeline.py --image "path/to/your/image.jpg"
```

### Running Individual Stages
*   **Refinement**: `python -m src.refinement.refinement_runner`
*   **Enrichment**: `python -m src.enrichment.enrichment_runner`

### Training & Using TTS System

**Quick Start**:
```bash
# Interactive guide for dataset validation, training, and inference
python quickstart_tts.py
```

**Train Models from Scratch**:
```bash
# Download LJSpeech dataset
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xvjf LJSpeech-1.1.tar.bz2

# Train both acoustic and vocoder models
python examples/train_tts_example.py \
    --mode both \
    --data_dir LJSpeech-1.1 \
    --epochs 1000
```

**Generate Speech**:
```bash
# Interactive synthesis
python examples/inference_tts_example.py \
    --interactive \
    --acoustic_checkpoint outputs/training/acoustic/final_model.pt \
    --vocoder_checkpoint outputs/training/vocoder/final_model.pt

# Synthesize single text
python examples/inference_tts_example.py \
    "Hello, welcome to Project Astrion!" \
    --acoustic_checkpoint outputs/training/acoustic/final_model.pt \
    --vocoder_checkpoint outputs/training/vocoder/final_model.pt \
    --output greeting.wav
```

**More Details**: See `examples/README.md` and `src/speech/TRAINING_GUIDE.md`

---

## 📊 Result Artifacts
All pipeline results are stored in `src/scene-graph/results/`:
*   `raw_scene_graph.json`: Vision-only triplets.
*   `refined_scene_graph.json`: Symbolic cleaned triplets.
*   `enriched_scene_graph.json`: Final output with hundreds of inferred common-sense facts.

---

## 🔮 Future Roadmap
*   **Temporal Reasoning**: Extending the pipeline to video sequences.
*   **Source Expansion**: Integrating Wikidata, Visual Genome, and Roget's Thesaurus.
*   **Visual Question Answering (VQA)**: Using the enriched scene graph to answer complex natural language queries about the scene.
