# Speech Processing Module: Neural Text-to-Speech with NVIDIA Tacotron 2

## 📋 Overview

The speech processing module implements a **two-stage neural text-to-speech (TTS) pipeline** that converts raw text into high-fidelity human-like speech using state-of-the-art deep learning models **trained from scratch** on the LJSpeech dataset.

```
Text → [Text Frontend] → [G2P] → [Tacotron 2] → [WaveGlow] → Audio
```

## 🏗️ Architecture

### Stage 1: Text Frontend (NVIDIA English Cleaners)

**Module**: `text_frontend.py`

Normalizes raw text input by:

- **Expanding abbreviations**: "Dr. Smith" → "Doctor Smith"
- **Converting numbers**: "123" → "one hundred twenty three"
- **Expanding punctuation**: "Hello!" → "hello exclamation mark"
- **Standardizing format**: Makes text suitable for TTS models

### Stage 2: Acoustic Model (NVIDIA Tacotron 2)

**Module**: `acoustic.py`

**Model Architecture**: Attention-based sequence-to-sequence model

- **Task**: Convert text/phonemes to Mel Spectrograms autoregressively
- **Input**: Phoneme sequences
- **Output**: Mel spectrograms (shape: [batch, T_mel, 80])
- **Training**: Models trained from scratch (not pretrained)
- **Training Data**: LJSpeech dataset (22.5 kHz, ~24 hours of clean speech)
- **Key Features**:
  - **Attention-based sequence-to-sequence modeling**: Enables robust alignment between input text and output speech
  - **Autoregressive prediction**: Generates mel spectrograms frame-by-frame with context from previous frames
  - **Encoder-Decoder architecture**: Encoder extracts linguistic features, decoder generates mel spectrograms
  - Trained from scratch on single-speaker, studio-quality recordings

**Technical Details**:

- Uses location-sensitive attention mechanism for monotonic alignment
- Predicts mel spectrograms autoregressively using recurrent neural networks
- Outputs 80-dimensional mel spectrogram features
- Optimized for naturalness and prosody in speech synthesis

### Stage 3: Vocoder (NVIDIA WaveGlow)

**Module**: `vocoder.py`

**Model Architecture**: Flow-based generative model

Converts mel spectrograms back to time-domain audio waveforms using:

- **Invertible transformations**: Reversible neural network layers that map between mel spectrograms and audio
- **Gaussian sampling**: Samples from learned Gaussian distributions for high-quality audio generation
- **Flow-based architecture**: Efficient and stable generative modeling
- Pre-trained on LJSpeech dataset (22.5 kHz)

**Technical Details**:

- WaveGlow combines Glow (flow-based generative model) and WaveNet-style audio generation
- Uses coupling layers and invertible 1x1 convolutions
- Enables parallel waveform synthesis (faster than autoregressive models)
- Produces high-fidelity audio with natural prosody and intonation

### Supporting Components

#### Grapheme-to-Phoneme (G2P)

**Module**: `g2p.py`

- Converts written text to phonetic representations
- Uses `g2p-en` library for ARPAbet phoneme sequences

#### Tokenizer

**Module**: `tokenizer.py`

- Encodes phoneme sequences into token IDs
- Compatible with Tacotron 2 input format

#### Utilities

**Module**: `utils.py`

- Audio I/O and waveform processing
- WAV file saving functionality

## 📊 Data Flow

```
1. Raw Text Input
   ↓
2. Text Frontend (Normalization)
   "Hi Dr. Smith!" → "hi doctor smith"
   ↓
3. G2P (Grapheme-to-Phoneme)
   "hi doctor smith" → ["HH", "AY1", "D", "AA1", ...]
   ↓
4. Tokenization
   Phonemes → Token IDs: [15, 32, 8, 21, ...]
   ↓
5. Tacotron 2 (Acoustics)
   Token IDs → Mel Spectrograms [1, T_mel, 80]
   ↓
6. WaveGlow (Vocoder)
   Mel Spectrograms → Audio Waveform [1, T_audio]
   ↓
7. Output
   audio.wav (22.5 kHz PCM)
```

## 🚀 Usage

### Interactive Demo

```bash
python src/speech/demo.py
```

Enter text prompts and the system will generate speech in real-time.

### Programmatic Usage

```python
from src.speech.model import TTSModel

# Initialize once
model = TTSModel()

# Synthesize speech from text
model.synthesize("Hello, how are you?", output_path="greeting.wav")
```

### Command-Line Inference

```bash
python src/speech/inference.py "Your text here"
python src/speech/inference.py "Your text here" output.wav
```

## 🔧 Key Features

### 1. End-to-End Differentiability

All components are implemented in PyTorch, enabling training and fine-tuning from scratch.

### 2. Training from Scratch

- Models are trained from scratch (not pretrained)
- Full control over training hyperparameters and data
- Can be fine-tuned on custom datasets
- Uses LJSpeech dataset for initial training

### 3. Modular Design

Each component (text frontend, acoustic, vocoder) can be:

- Independently tested and trained
- Replaced with alternatives
- Fine-tuned on new datasets
- Evaluated separately

### 4. Text Normalization

Robust handling of:

- Abbreviations and contractions
- Numbers and currencies
- Punctuation and special characters
- Mixed-case and unusual formatting

## 🎓 Training from Scratch

### Dataset Preparation

1. **Download LJSpeech Dataset**:

   ```bash
   wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
   tar -xvjf LJSpeech-1.1.tar.bz2
   ```

2. **Dataset Structure**:
   ```
   LJSpeech-1.1/
   ├── metadata.csv          # Text transcripts
   └── wavs/                 # Audio files
       ├── LJ001-0001.wav
       ├── LJ001-0002.wav
       └── ...
   ```

### Training the Acoustic Model (Tacotron 2)

Train Tacotron 2 from scratch on LJSpeech:

```bash
python -m src.speech.train \
    --model acoustic \
    --data_dir /path/to/LJSpeech-1.1 \
    --output_dir outputs/training/acoustic \
    --epochs 1000 \
    --batch_size 32 \
    --lr 1e-3 \
    --save_every 10
```

**Training Parameters**:

- **Epochs**: 1000 (typically requires 200-300 epochs for good results)
- **Batch Size**: 32 (adjust based on GPU memory)
- **Learning Rate**: 1e-3 (with warmup and decay)
- **Optimizer**: Adam
- **Loss**: L1 loss on mel spectrograms

**Expected Training Time**:

- On GPU (RTX 3090): ~3-5 days
- On CPU: Not recommended (weeks)

### Training the Vocoder (WaveGlow)

Train WaveGlow vocoder from scratch:

```bash
python -m src.speech.train \
    --model vocoder \
    --data_dir /path/to/LJSpeech-1.1 \
    --output_dir outputs/training/vocoder \
    --epochs 1000 \
    --batch_size 16 \
    --lr 2e-4 \
    --save_every 10
```

**Training Parameters**:

- **Epochs**: 1000
- **Batch Size**: 16 (vocoder requires more memory)
- **Learning Rate**: 2e-4
- **Optimizer**: Adam with step decay

### Training Both Models Sequentially

```bash
python -m src.speech.train \
    --model both \
    --data_dir /path/to/LJSpeech-1.1 \
    --output_dir outputs/training \
    --epochs 1000
```

### Using Trained Checkpoints for Inference

After training, load your checkpoints:

```python
from src.speech.model import TTSModel

# Load with trained checkpoints
model = TTSModel(
    acoustic_checkpoint="outputs/training/acoustic/final_model.pt",
    vocoder_checkpoint="outputs/training/vocoder/final_model.pt"
)

# Synthesize speech
model.synthesize("Hello world", "output.wav")
```

### Monitoring Training Progress

Training logs are saved to TensorBoard:

```bash
tensorboard --logdir outputs/training/acoustic/logs
tensorboard --logdir outputs/training/vocoder/logs
```

View metrics:

- Training loss curves
- Learning rate schedules
- Gradient norms

## 📦 Dependencies

Required packages (see `requirements.txt`):

- `torch` - Deep learning framework (with CUDA for GPU training)
- `torchvision` - Vision utilities
- `torchaudio` - Audio processing and mel spectrogram computation
- `coqui-tts` - TTS model implementations (Tacotron 2, WaveGlow)
- `g2p-en` - Grapheme-to-phoneme conversion
- `librosa` - Audio processing
- `inflect` - Number-to-word conversion
- `soundfile` - WAV file I/O
- `tensorboard` - Training monitoring and visualization
- `tqdm` - Progress bars for training loops

## 🎛️ Configuration

### Training Configuration

Modify training hyperparameters in `train.py` or via command-line arguments:

```python
# Acoustic Model (Tacotron 2)
config.epochs = 1000
config.batch_size = 32
config.lr = 1e-3
config.warmup_steps = 4000

# Vocoder (WaveGlow)
config.epochs = 1000
config.batch_size = 16
config.lr = 2e-4
```

### Model Architecture Configuration

Default configurations are defined in:

- `acoustic.py` - `_create_default_config()` method
- `vocoder.py` - `_create_default_config()` method

Custom configs can be provided via JSON/YAML files:

```bash
python -m src.speech.train \
    --model acoustic \
    --acoustic_config configs/tacotron2_custom.json \
    --data_dir /path/to/LJSpeech-1.1
```

Modify `vocoder.py`:

```python
# Current: HiFi-GAN
vocoder_name = "vocoder_models/en/ljspeech/hifigan_v2"

# Alternative:
vocoder_name = "vocoder_models/en/ljspeech/waveglow"
```

## 🧪 Testing

### Test Text Frontend

```bash
python src/speech/text_frontend.py
```

Outputs normalized versions of test sentences:

```
Original:   "Dr. Smith said, 'I have 5 apples!'"
Normalized: "doctor smith said i have five apples"
```

### Test Full Pipeline

```bash
python src/speech/inference.py "Test sentence for audio synthesis"
```

## 📈 Performance

- **Inference Speed**: ~1-2 seconds for 10 seconds of speech (on GPU)
- **Quality**: High-fidelity audio comparable to natural speech
- **Memory**: ~2GB GPU VRAM required for inference
- **Audio Quality**: 22.05 kHz sample rate (suitable for speech)

## 🔬 Architecture Details

### Tacotron 2 Model Specifics

**Encoder** (handles text/phoneme input):

- Embedding layer → Convolutional layers → RNN layers
- Learns to extract linguistic features

**Attention Mechanism**:

- Bahdanau-style attention
- Robust alignment between input phonemes and output mel frames

**Decoder** (generates mel spectrograms):

- Autoregressive RNN (LSTM)
- Generates one mel frame at a time
- Uses attention context from encoder

**Stopnet**:

- Predicts end of sequence
- Prevents infinite generation

### Mel Spectrogram Details

- **Frequency bins**: 80 (logarithmic scale)
- **Hop length**: 256 samples @ 22.05 kHz
- **Window size**: 1024 samples
- **Number of FFT points**: 1024

## 🛠️ Future Enhancements

1. **Multi-speaker support**: Fine-tune on datasets with multiple speakers
2. **Emotion control**: Add emotion embeddings for expressive speech
3. **Real-time processing**: Stream generation for low-latency applications
4. **Voice cloning**: Few-shot speaker adaptation
5. **Speed control**: Adjustable speech rate without pitch change

## 📚 References

- **Tacotron 2**: [Natural TTS Synthesis by Conditioning Wavenet on Mel-Spectrogram Predictions](https://arxiv.org/abs/1712.05884)
- **HiFi-GAN**: [Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis](https://arxiv.org/abs/2010.05646)
- **LJSpeech Dataset**: [The LJ Speech Dataset](https://keithito.com/LJ-Speech-Dataset/)
- **Coqui TTS**: [Open-source text-to-speech framework](https://github.com/coqui-ai/tts)

## 📄 License

Part of Project Astrion - Neuro-Symbolic Vision & Commonsense Reasoning Initiative
