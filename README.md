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

### Training & Using TTS System (SimpleTTS + SimpleVocoder)

#### **Setup**

**Install Dependencies**:
```bash
pip install -r requirements.txt
```

**Download LJSpeech Dataset** (optional, for training):
```bash
python download_ljspeech.py
```
This downloads 13,100 real speech samples to `LJSpeech-1.1/` (1.3 GB).

---

#### **Option 1: Web Interface (Recommended for Users)** 🌐

Launch the interactive Flask web app with text input and gender voice selection:

```bash
python web_tts_app.py
```

Then open your browser to: **http://127.0.0.1:5000**

**Features**:
- Text input (up to 500 characters)
- Gender selection (Female: Zira/Jenny/Aria, Male: David/Mark/George)
- Real-time speech synthesis with audio player
- Download generated WAV files

---

#### **Option 2: Command-Line Synthesis**

**Basic Usage**:
```bash
python tts_inference.py "Hello, welcome to Project Astrion!" --output greeting.wav
```

**With Flags**:
```bash
# Force System.Speech SAPI fallback (faster on Windows)
python tts_inference.py "Your text here" --output output.wav --force_sapi

# Specify output directory
python tts_inference.py "Your text here" --output_dir ./my_audio --force_sapi
```

**Output**: Generated WAV file with post-processing (DC removal, loudness normalization, stereo)

---

#### **Option 3: Train Models from Scratch**

**Step 1: Train Acoustic Model (TTS)**:
```bash
python simple_train.py --epochs 20 --batch_size 8 --max_samples 5000
```

Output checkpoint: `outputs/simple_tts/model.pt`

**Step 2: Train Vocoder**:
```bash
python train_vocoder.py --epochs 20 --batch_size 8 --max_samples 5000
```

Output checkpoint: `outputs/simple_tts/vocoder.pt`

**Parameters**:
- `--epochs`: Training epochs (default: 5)
- `--batch_size`: Batch size (default: 8)
- `--max_samples`: Max samples to use from LJSpeech (default: 512, max: 13100)
- `--lr`: Learning rate (default: 0.001)
- `--device`: `cuda` or `cpu` (auto-detected)

**Step 3: Visualize Training Metrics**:
```bash
python plot_training_metrics.py
```

Generates 3 PNG plots in `outputs/simple_tts/metrics/plots/`:
- `simple_tts_metrics.png` - TTS loss curves (MSE, MAE, RMSE, accuracy)
- `vocoder_metrics.png` - Vocoder loss curves (L1, RMSE, SNR, accuracy)
- `combined_metrics.png` - Overlaid loss and accuracy comparison

---

#### **Model Architecture**

**SimpleTTS** (Text → Mel-Spectrogram):
- Character-level embedding → Bidirectional GRU encoder → GRU decoder
- Output: 80-bin mel-spectrogram at 86 Hz frame rate
- Trained on LJSpeech with MSE loss

**SimpleVocoder** (Mel-Spectrogram → Audio):
- RNN-based mel upsampler
- Upsampling factor: 256× (22050 Hz audio from ~86 Hz mel frames)
- Trained on LJSpeech with L1 loss

**Fallback Chain** (for robustness):
1. Neural vocoder (trained)
2. Windows System.Speech SAPI (high-quality, gender-based voice selection)
3. Griffin-Lim phase reconstruction (backup)

---

#### **Key Files**

| File | Purpose |
|------|---------|
| `simple_train.py` | Train acoustic TTS model |
| `train_vocoder.py` | Train vocoder model |
| `tts_inference.py` | Text-to-speech synthesis with fallback chain |
| `web_tts_app.py` | Flask web interface |
| `plot_training_metrics.py` | Visualize training metrics |
| `templates/tts_index.html` | Web UI template |
| `src/speech/model.py` | SimpleTTS architecture |
| `src/speech/vocoder.py` | SimpleVocoder architecture |

**More Details**: See [`src/speech/TRAINING_GUIDE.md`](src/speech/TRAINING_GUIDE.md) and [`src/speech/ARCHITECTURE.md`](src/speech/ARCHITECTURE.md)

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
