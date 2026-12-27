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
  - **FrameNet**: Provides semantic frames and their roles.
  - **ATOMIC**: Provides inferential commonsense connecting intent and causal events.
- **Node Embeddings**: Entities are converted into 768-dimensional embeddings using `Sentence-Transformers (SBERT)` and indexed via `FAISS`.
- **Entity Merging**: Nodes with a similarity of at least 0.88 and a shared neighbour are merged. Pairs from 0.70 upwards are linked by a `SameAs` candidate edge.

### Phase II: The Scene Perception Pipeline (The "Eyes")
`src/pipeline.py` runs the whole phase for the API, the Streamlit app and the command-line tools.

1. **Object Detection (YOLO26n)**: The UI can switch between the weights trained **before** and **after** augmentation. If they are not on the machine, the official COCO `yolo26n.pt` is used.
2. **Relation Prediction**: Every pair of objects gets relations from two sources:
   - **Geometry rules** (`geometry_relations.py`) for directions, support, containment, nearness and simple actions, computed from the boxes.
   - A **relation model** (`relation_infer.py`): label, box and optional ViT-B/16 features, a context Transformer over objects, a second one over object pairs, then an MLP and softmax. It adds actions and depth (`riding`, `wearing`, `behind`, ...), and is only used when a trained checkpoint exists.
3. **Symbolic Refinement**: Drops duplicate detections, relations that the boxes contradict, and actions the subject cannot perform (a `cat` cannot be `riding`). An action with no support in the CSKG keeps its place with a lower confidence, because a commonsense graph is never complete.
4. **Graph Enrichment**: Adds `UsedFor`, `CapableOf`, `IsA`, `HasProperty`, `MadeOf` and causal facts from the CSKG. Concepts are looked up by exact name, and the best three facts per relation are kept.

### Phase III: Interrogation & Speech Engine (The "Voice")

1. **Speech-to-Text (STT)**: The browser's recording is converted with ffmpeg and transcribed by Google Speech Recognition. If that fails you get an error message; you can also type the question.
2. **Reasoning**:
   - With a Gemini key and Neo4j, **Gemini 2.5 Flash** writes a Cypher query. It is checked to be read-only, executed in a read transaction, and its result is phrased as a sentence.
   - Otherwise, or if that fails, a deterministic **symbolic reasoner** answers from the scene graph.
   - Every answer comes with its evidence: the query, its records and the supporting facts.
3. **Text-to-Speech (TTS)**: Coqui FastPitch, with pyttsx3 as fallback.

### Phase IV: Spatio-Temporal Video Processing
1. **Frame Sampler**: Up to 16 frames, spread evenly over the whole clip.
2. **Object Tracker**: Keeps names such as `dog_1` stable by matching boxes on overlap (IoU) and centre distance.
3. **Temporal Graph Builder**: Records with timestamps when objects appear, disappear or move, and when a relation changes.
4. **Graph Memory**: Merges all frames into one graph. Each relation stores when it was first and last seen.

### Application Stack Outline
* **Backend Infrastructure**: `Flask REST API` deployed on `0.0.0.0:5000` executing heavyweight PyTorch computational matrices asynchronously.
* **Frontend Web Application**: `Next.js 16` deployed on `0.0.0.0:3000`. Built using strict Vanilla CSS styling (Simulating dynamic Voice states similar to ChatGPT's organic wave-pulse UX) and utilizing `react-force-graph-2d` for interactive D3 graph rendering.

---

## 🚀 Installation & Setup

### Prerequisites
* Python 3.10+ (Tested extensively on Python 3.13 / Windows)
* Node.js (v18+)
* Neo4j Database Instance (optional: without it, no commonsense knowledge is added)
* Gemini API Key (optional: without it, the symbolic reasoner answers)

### 1. Backend Setup (Flask & AI Models)
Navigate to the project directory and install the required Python packages:

```bash
# Clone the repository
git clone https://github.com/The-Departed/Project-Astrion.git
cd Project-Astrion

# Install Python ML dependencies
pip install -r requirements.txt

# Add your own keys. .env is git-ignored: never commit it.
cp .env.example .env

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

### 3. Command Line

```bash
python src/inference/realtime_pipeline.py --image photo.jpg --question "Where is the cat?" --no-speech
python src/video/video_pipeline.py --video clip.mp4 --query "Did the dog move?"
```

### 4. Training the Relation Model

```bash
cd src/scene-graph/scene-graph-construction
python train_relations.py --annotations sg_train_annotations.json --test sg_test_annotations.json
```
This reads the Stanford VRD scene-graph files or Visual Genome's `relationships.json`. Add `--images DIR` to train with ViT features as well (use a GPU). The checkpoint and `metrics.json` are written to `src/scene-graph/relation_model/`.

The checkpoint in the repository was trained on labels and boxes of the VRD training images. On the 1,000 VRD test images it names the annotated relation correctly for **64.1%** of 16,704 related pairs (always answering "on": 28.1%), and the right one is in its top three for 88.5%. Averaged over predicates the recall is 44.7%, because rare relations are much harder. Details: `src/scene-graph/relation_model/metrics.json`.

### 5. Tests and Evaluation

```bash
pytest tests                             # offline
NEO4J_TEST_URI=bolt://localhost:7687 pytest tests   # also runs against a disposable Neo4j
python src/evaluation/evaluate_qa.py     # question-answering benchmark
```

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
2. Click the center microphone circle and speak, or type your question.
3. Ask a semantic query related to the uploaded scene. *(e.g., "What specific objects are directly overlapping with the dining table?")*.
4. Wait for Neural Compilation (Represented by a spinning pulse track). 
5. Play the spoken answer, and open **How was this answered?** to see the query and the facts behind it.

---
## 📦 Directory Structure

```text
├───src 
│   ├───frontend/                # Next.js 16 Web Application Source Code
│   │   ├───public/              # Application Logos and Local Static Files
│   │   └───src/app/             # React Architecture (page.tsx, globals.css)
│   ├───pipeline.py              # Perception pipeline shared by every entry point
│   ├───core/                    # Settings, vocabulary, geometry, CSKG client
│   ├───evaluation/              # Question-answering benchmark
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
