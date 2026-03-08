# Project Astrion: Neuro-Symbolic Agent Pipeline 🌌

**Project Astrion** is a real-time neuro-symbolic AI initiative designed to build a unified, high-quality Commonsense Knowledge Graph (CSKG) and leverage it for advanced visual and conversational reasoning. It actively bridges the gap between raw computer vision detections and human-like common sense by integrating local inference engines with Cloud LLMs and Graph Databases.

---

## 🏗️ Deep-Dive Architecture

The project is structured around a highly decoupled, three-phase architecture that moves from robust offline knowledge generation to dynamic, real-time visual reasoning and speech synthesis.

### Phase I: The Knowledge Base (The "Brain")
Before the system can reason, it must possess structural human knowledge. 
- **Graph Database Engine:** The backbone is powered by a live **Neo4j Graph Database**.
- **Data Ingestion & Canonicalization:** We integrated varied ontology datasets:
  - **WordNet**: Provides the baseline taxonomic hierarchy (e.g., `Dog` -> `IsA` -> `Animal`).
  - **ConceptNet**: Injects massive general knowledge relations (e.g., `Keyboard` -> `UsedFor` -> `Typing`).
  - **ATOMIC**: Provides inferential commonsense connecting intent and causal events.
- **Node Embeddings**: Entities are converted into 768-dimensional vectorized embeddings using `Sentence-Transformers (SBERT)` and indexed via `FAISS`. This allows the pipeline to query "similar" concepts if an exact match isn't found during relation derivation.

### Phase II: The Scene Perception Pipeline (The "Eyes")
Located entirely within the `src/scene-graph` module, this phase processes raw pixel data into symbolic graphs.

1. **Object Detection (YOLOv8)**: 
   - We utilize highly optimized Ultralytics `YOLO26n` models to map physical visual subjects.
   - The UI natively supports dynamically swapping between **"Before Augmentation"** (Base weights) and **"After Augmentation"** (Custom fine-tuned weights) to analyze model efficacy.
2. **Contextual Feature Extraction (Vision Transformer - ViT)**: 
   - A secondary Vision Transformer extracts localized regions-of-interest (ROIs) from the bounding boxes.
   - A contextual Transformer translates these bounding arrays to predict structural predicate bounds (inferring spatial relationships like `OVERLAPPING`, `NEXT_TO`, `INSIDE`).
   - *Output:* A Raw Scene Graph `(Subject, Predicate, Object)` mapped dynamically.
3. **Symbolic Refinement by Neo4j**: 
   - Deep neural nets often hallucinate. The Raw Triplets are verified against the Neo4j CSKG.
   - The **Predicate Validator** queries Cypher paths. If ViT predicts `(Cat)->[DRIVING]->(Car)`, the Neo4j ontology structurally invalidates it, eliminating downstream neural hallucinations.
4. **Graph Enrichment**: 
   - Sane triplets are cross-referenced with Neo4j affordances, generating implicit knowledge. For example, detecting `[Person, HOLDING, Umbrella]` logically expands to append `[Umbrella, UsedFor, Block Rain]`.

### Phase III: Interrogation & Speech Engine (The "Voice")
When the user wants to understand the image dynamically, they utilize the Next.js audio portal.

1. **Speech-to-Text (STT)**: 
   - The frontend's React Native MediaRecorder streams WebM/WAV payloads directly into Python. `Google SpeechRecognition` translates the acoustic waveforms into raw text questions.
2. **Gemini 2.5 Relational Reasoning**:
   - The system utilizes the `GraphReasoner` object. The active Neo4j schema bounds, current temporal graph states, and the STT transcription are forwarded as an extensive prompt payload.
   - **Google Gemini 2.5 Flash** operates as a Cypher translating layer: It synthesizes a deterministic Cypher query, runs it instantly against the active database session, extracts Neo4j metric results, and shapes a natural language sentence (e.g., "The cat is currently sitting on the red chair.").
3. **Synthetic Generative Audio (TTS)**:
   - Synthesizes complex phonemic IPAs directly to 22.05kHz `.wav` buffers in faster-than-real-time rendering.

### Phase IV: Spatio-Temporal Video Processing
To upgrade from static frames to dynamic temporal understanding, the system orchestrates a rolling graph memory.
1. **Dynamic Frame Sampler**: Bypasses total CPU exhaustion by stepping through video data selectively (e.g. 5fps intervals).
2. **ByteTrack IoU Identification**: Preserves physical bounding box IDs (e.g., `person_17`, `dog_3`) linearly across hundreds of neural extraction frames.
3. **Temporal Graph Builder**: Mathematically extracts relational action deltas (`[Appearance]`, `[Disappearance]`, `[Movement]`, `[Action Transitions]`) by comparing `Graph_t` to `Graph_t-1`. 
4. **Graph Memory Cache**: Pushes active Neo4j-verified JSON graphs into a temporal sliding window, feeding Gemini 2.5 Flash an aggregated "History of Action" allowing questions like *"Did the dog sit down?"* to be contextually answered despite the dog currently standing.

### Application Stack Outline
* **Backend Infrastructure**: `Flask REST API` deployed on `0.0.0.0:5000` executing heavyweight PyTorch computational matrices asynchronously.
* **Frontend Web Application**: `Next.js 16` deployed on `0.0.0.0:3000`. Built using strict Vanilla CSS styling (Simulating dynamic Voice states similar to ChatGPT's organic wave-pulse UX) and utilizing `react-force-graph-2d` for interactive D3 graph rendering.

---

## 🚀 Installation & Setup

### Prerequisites
* Python 3.10+ (Tested extensively on Python 3.13 / Windows)
* Node.js (v18+)
* Neo4j Database Instance
* Gemini API Key

### 1. Backend Setup (Flask & AI Models)
Navigate to the project directory and install the required Python packages:

```bash
# Clone the repository
git clone https://github.com/The-Departed/Project-Astrion.git
cd Project-Astrion

# Install Python ML dependencies
pip install -r requirements.txt
pip install flask-cors

# Start the Flask Inference Server
python src/inference/api.py
```
*(The PyTorch REST API will launch quietly on `http://localhost:5000`)*

### 2. Frontend Setup (Next.js Application)
Open a new terminal session and launch the Node framework interface:

```bash
cd src/frontend

# Install React dependencies
npm install

# Start the Next.js Development Server
npm run dev
```
*(The frontend dashboard will active launch securely on `http://localhost:3000`)*

---

## 🛠️ Usage Workflow

### Step 1: Navigating the User Interface
Open `http://localhost:3000` in a web browser. You will observe two primary navigation suites: **Scene Perception** and **Interrogation & Reasoning**.

### Step 2: Extracting a Scene Graph (Images & Video)
1. Ensure the "Scene Perception" tab is active.
2. Set your physical YOLO weights: Selecting between **After Augmentation** (Custom tuned) or **Before Augmentation** (Stock baseline).
3. Upload an target image matrix (JPG/PNG) or Video File (MP4/WEBM) via the Drag-and-Drop system. 
4. Trigger the pipeline. Observe the right-side data-grid rendering:
   - Evaluated visual bounding structures overlayed accurately on the HTML Canvas.
   - Categorical tabular JSON breakdowns (Raw, Refined, Enriched).
   - **Neo4j Vector View**: Dynamically pulls up a physics-bound node interactive visualizer to study the graph nodes in a D3 format.

### Step 3: Speak with the Graph Agent
1. Navigate to the "Interrogation & Reasoning" tab.
2. Click the center microphone circle. The ChatGPT-styled gradient loop ring will pulse organically, signifying active media recording.
3. Verbally ask a semantic query related to the uploaded scene. *(e.g., "What specific objects are directly overlapping with the dining table?")*.
4. Wait for Neural Compilation (Represented by a spinning pulse track). 
5. A dynamic Generative Audible response block will deploy, playing the synthesized voice answers alongside visual script tracking.

---
## 📦 Directory Structure

```text
├───src 
│   ├───frontend/                # Next.js 16 Web Application Source Code
│   │   ├───public/              # Application Logos and Local Static Files
│   │   └───src/app/             # React Architecture (page.tsx, globals.css)
│   ├───inference/               
│   │   └───api.py               # Flask RESTful Bridge (Model entrypoint)
│   ├───reasoning/               # Cypher Generation / Gemini Pipeline
│   ├───speech/                  # Coqui TTS / STT audio logic
│   ├───scene-graph/             
│   │   ├───results/             # Temporary outputs (.json graphs, .wav voices)
│   │   └───yolo/                # Weights for Perception Pipelines (.pt files)
│   └───video/                   # Temporal Object Tracking & SAMplers
└───requirements.txt             # Python Package Listing
```
