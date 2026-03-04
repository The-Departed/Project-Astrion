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
Located in `src/speech/`, this module implements a complete TTS pipeline trained from scratch on the **LJSpeech-1.1 Dataset** (13,100 short audio clips of a single female speaker, providing ~24 hours of clean speech). 

Modern neural TTS generation splits the workload into two distinct stages handled by separate neural networks:

## 🚀 Installation & Execution

### Prerequisites
- Python 3.8+
- pip

### 1. Install Requirements
Navigate to the project directory and install the required Python packages:
```bash
pip install -r requirements.txt
```

### 2. Running the System

**Run the Web Interface (Recommended):**
```bash
python src/speech/web/web_tts_app.py
```
*Then open http://127.0.0.1:5000 in your browser.*

**Run via Command Line:**
```bash
python src/speech/cli/tts_inference.py "Your text here"
```

---

## 1. Dataset Description (LJSpeech-1.1)
The system is trained on **LJSpeech-1.1**, a public-domain speech dataset consisting of 13,100 short audio clips featuring a single female speaker reading passages from non-fiction books.
- **Duration**: ~24 hours of clean speech.
- **Sampling Rate**: 22,050 Hz.
- **Structure**: 
  - `wavs/`: Contains 13,100 `.wav` files (e.g., `LJ001-0001.wav`).
  - `metadata.csv`: Ground-truth transcripts separated by `|`, containing the filename, original text, and normalized text.
- **Selection Rationale**: LJSpeech is the industry standard for single-speaker TTS benchmarking due to its high recording quality, precise transcript alignment, and lack of background noise.

## 2. Data Preprocessing Pipeline
To feed text and audio into the neural networks, a deterministic preprocessing pipeline is applied (`src/speech/simplified/simple_train.py`).

**A. Text Normalization & Vocabulary Construction**
Raw transcripts are converted into integer sequences.
- Characters are converted to ASCII integer IDs using `ord(c)`.
- Maximum sequence length is constrained (or padded) during batching. 
- Output Tensor Shape: `[batch_size, seq_len]` (e.g., `[8, 100]`).

**B. Waveform Loading & Resampling**
- Audio is loaded using `torchaudio`.
- If the audio is stereo, it is collapsed to mono via mean channels.
- If the original sample rate is not 22,050 Hz, it is resampled using `torchaudio.functional.resample`.
- Output Tensor Shape: `[batch_size, num_samples]` (e.g., `[8, 44100]` for a 2-second clip).

**C. Mel Spectrogram Generation**
Raw waveforms contain too much high-frequency variance for stable acoustic modeling. Instead, we use a **Mel Spectrogram**, which applies a Short-Time Fourier Transform (STFT) and maps the frequencies to the non-linear Mel scale (which mimics human hearing).
- Parameters: `n_fft=1024`, `hop_length=256`, `win_length=1024`, `n_mels=80`.
- Frequency bounds: `f_min=0.0 Hz`, `f_max=8000.0 Hz`.
- Log scaling: $S_{log} = \log(max(S, 10^{-5}))$ to compress dynamic range.
- Output Tensor Shape: `[batch_size, 80, time_frames]` (e.g., `[8, 80, 172]`).

## 3. Acoustic Model Architecture (SimpleTTS)
The `SimpleTTS` module is responsible for projecting character ID sequences into visual mel spectrograms.

**A. Character Embedding**
- **Purpose**: Maps sparse integer character IDs to dense continuous vectors.
- **Shape**: `[batch_size, seq_len] -> [batch_size, seq_len, 128]`.

**B. Bi-directional GRU Encoder**
- **Purpose**: A Bidirectional GRU (Gated Recurrent Unit) processes the character embeddings forward and backward simultaneously to capture full contextual dependency.
- **Shape**: `[batch_size, seq_len, 128] -> [batch_size, seq_len, 256]` (hidden_dim is doubled due to bidirectionality).

**C. GRU Decoder (Autoregressive Approximation)**
- **Purpose**: Expands the compressed text encoding across the time dimension to predict the mel spectrogram frame-by-frame.
- **Mechanism**: The first timestep of the encoder output is repeated `max_mel_len` times to create a time-aligned tensor. It is processed through a standard GRU.
- **Shape**: `[batch_size, time_frames, 256] -> [batch_size, time_frames, 128]`.

**D. Mel Projection**
- **Purpose**: A final dense (`nn.Linear`) layer projects the 128-dimensional hidden state down to exactly 80 mel frequency bins.
- **Output Shape**: `[batch_size, time_frames, 80]`.

## 4. Vocoder Architecture (SimpleVocoder)
Because mel spectrograms lack phase information, they cannot be played as audio. The `SimpleVocoder` is tasked with reconstructing the raw `[batch_size, num_samples]` waveform from the `[batch_size, time_frames, 80]` spectrogram.

**Architecture**:
- **Encoder**: A 3-layer sequential block mapping the 80 mel bins up to a latent space of 128 (`nn.Linear`, `ReLU`).
- **RNN Structure**: A 2-layer GRU processes the sequential mel frames to model complex wave oscillation dependencies over time.
- **Dense Reshaper**: Transposes the RNN output through multiple dense layers and compresses it using `Tanh()`.
- **Why `Tanh()`?**: Audio signal waveforms represent air pressure displacement varying between positive and negative values. `Tanh` naturally constrains the neural output to $[-1.0, 1.0]$.
- **Final Shape**: `[batch_size, time_frames]`.

## 5. Loss Functions and Optimization
The pipeline utilizes targeted loss functions optimized via **Adam** (`lr=1e-3`).

**A. SimpleTTS Loss (Mean Squared Error)**
- **Function**: $MSE = \frac{1}{N} \sum (Y_{pred} - Y_{true})^2$
- **Rationale**: The acoustic model generates continuous 2D maps. MSE heavily penalizes large pixel-level outliers in the spectrogram prediction. We use a Boolean mask to ignore padded frames, ensuring the loss only propagates through valid sequence lengths.

**B. SimpleVocoder Loss (L1 Loss / Mean Absolute Error)**
- **Function**: $L1 = \frac{1}{N} \sum |Y_{pred} - Y_{true}|$
- **Rationale**: For audio waveforms, L1 loss prevents the model from generating smoothed "muffled" averages (which MSE often triggers in audio). It forces the network to capture sharper peaks and valleys in the harmonic wave structure.

**Optimization Mechanics**: Gradients flow via backpropagation through time (BPTT). Gradients are clipped to `max_norm=1.0` to prevent exploding gradients inherent in deep RNNs.

## 6. Training Pipeline Structure
**DataLoader Mechanics**: 
- Using standard `Torch.utils.data.DataLoader`.
- A custom `collate_batch` function calculates the maximum `text_len`, `audio_len`, and `mel_len` for the current batch and applies zero-padding dynamically.

**Training Loop (per epoch)**:
1.  **Forward Pass**: The loaded `text_ids` are pushed through `SimpleTTS` to generate `mel_pred`. Separately, `mel_targets` are pushed through `SimpleVocoder` to generate `audio_pred`.
2.  **Loss Calculation**: Computes MSE against masked Spectrogram targets and L1 against adaptive-averaged Audio targets.
3.  **Backpropagation**: Evaluates `loss.backward()` to derive gradients.
4.  **Step**: Applies `optimizer.step()` to update the underlying weights of embeddings, GRUs, and Linear layers.
5.  **Checkpointing**: Saves structural weights via `torch.save(model.state_dict())` to `outputs/simple_tts/model.pt` and `vocoder.pt`.

## 7. Inference Pipeline Structure
During deployment (`cli/tts_inference.py`), the pipeline runs sequentially without truth labels:
1.  **Loading**: `model.load_state_dict(...)`
2.  **Mode Switching**: `model.eval()` disables Dropout and BatchNorm. `torch.no_grad()` prevents the computational graph from tracing gradients, heavily reducing VRAM.
3.  **Forward Execution**: text → `text_ids` → `SimpleTTS` → `mel_spectrogram` → `SimpleVocoder` → `audio_frames`.
4.  **Audio Reconstruction**: Because `SimpleVocoder` predicts waveform frames grouped by time chunks, we utilize `repeat_interleave(hop_length)` to seamlessly stretch the predictions out to 22,050 Hz lengths.
5.  **Fallback**: The output is evaluated using Zero Crossing Rate (ZCR). If the network hallucinated silence, a Griffin-Lim phase reconstruction approximation algorithm (`torchaudio.transforms.GriffinLim`) runs natively on the outputted Mel Spectrogram to salvage the audio.

## 8. Folder and File Structure
```text
src/speech/
├── simplified/
│   ├── simple_train.py      # Architecture defs and training loop for SimpleTTS (Acoustic)
│   ├── vocoder.py           # Architecture defs for SimpleVocoder and UpsamplingVocoder
│   ├── train_vocoder.py     # Training loop executing L1 loss over SimpleVocoder
│   └── test_mel_generation.py # Dev script to plot isolated Mel spectrogram predictions to .png
├── cli/
│   ├── tts_inference.py     # End-to-end inference script tying loaded checkpoint models together
│   ├── download_ljspeech.py # Utility to wget and untar dataset
│   └── plot_training_metrics.py # Utility to parse generated JSON logs into Matplotlib graphs
└── web/
    ├── web_tts_app.py       # Flask server acting as backend router
    └── templates/
        └── tts_index.html   # Frontend minimal HTML/CSS interface with integrated audio player
```

## 9. CLI Inference Workflow
The CLI script provides direct access to the neural network predictions via Argparse parameters.

**Command Structure**:
```bash
python src/speech/cli/tts_inference.py "Research string" --output custom.wav 
```
Variables pass down through `synthesize_speech()`, evaluating tensors dynamically under `torch.no_grad()`. The output array runs through `_normalize_to_int16()` and `_finalize_wav_for_audibility()` which removes DC offsets, normalizes RMS volumes, and creates a stereo matrix via `np.stack([x, x], axis=1)` before saving via `scipy.io.wavfile.write()`.

## 10. Web UI Integration
This project features a lightweight Python Flask server bridging the underlying scripts with a visual interface.
- **Routing**: `@app.get("/")` serves the raw `tts_index.html` structure. `@app.post("/synthesize")` catches the inputted Form Data. 
- **System Offloading**: Neural network inference on CPU architecture takes 10-15 seconds per sentence. To maintain a responsive UI in development, the `generate_speech()` handler intercepts the query and defaults to `System.Speech.Synthesis` (SAPI) on Windows, executing standard OS-level TTS via background PowerShell threading.
- **Audio Serving**: Generated `.wav` elements are piped precisely back to the DOM using `send_from_directory()` mounted to an absolute path directory tree.

## 11. Model Limitations
- **Prosody Monotony**: Due to simplified text feature vectors (lacking semantic parts-of-speech context), the Bi-GRU often predicts flat or heavily uniform cadence.
- **Lack of Attention Mechanism**: The acoustic model relies on repeating the first hidden state slice (`encoded[:, 0:1, :].repeat(1, max_mel_len, 1)`). It cannot learn alignment weights (e.g., matching the phoneme 's' specifically to frame 12); thus it relies purely on the decoder's memory cell.
- **Absence of Adversarial Training**: Standard GRU vocoders blur high-frequency bands, resulting in metallic or robotic artifacts. Industry standards rely on Generative Adversarial Networks (GANs) using discriminators to enforce absolute realism.

## 12. Future Improvements
- **Attention-Based Decoder / Transformer**: Upgrading the `SimpleTTS` to employ multi-head attention loops (`Location-Sensitive Attention` as seen in Tacotron 2 workflows) allows the model to "focus" on specific characters recursively. 
- **HiFi-GAN Integration**: Swapping `SimpleVocoder` out for a HiFi-GAN architecture would provide near-instantaneous synthesis utilizing transposed convolutions evaluated by a multi-period discriminator block.
- **Phoneme Frontend Processing**: Running raw text through an open-source G2P (Grapheme-to-Phoneme) module before embedding prevents the network from having to implicitly learn English pronunciation logic on top of frequency mappings.

