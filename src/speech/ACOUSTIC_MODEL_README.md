# Speech Processing Module: Neural Text-to-Speech with NVIDIA Tacotron 2

## 📋 Overview

The speech processing module implements a **two-stage neural text-to-speech (TTS) pipeline** that converts raw text into high-fidelity human-like speech using state-of-the-art deep learning models.

```
Text → [Text Frontend] → [G2P] → [Tacotron 2] → [HiFi-GAN] → Audio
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

- **Task**: Convert text/phonemes to Mel Spectrograms
- **Input**: Phoneme sequences
- **Output**: Mel spectrograms (shape: [batch, T_mel, 80])
- **Training Data**: LJSpeech dataset (22.5 kHz, ~24 hours of clean speech)
- **Key Features**:
  - Attention mechanism for robust alignment between text and speech
  - Autoregressive mel-spectrogram prediction
  - Trained on single-speaker, studio-quality recordings

### Stage 3: Vocoder (HiFi-GAN)

**Module**: `vocoder.py`

Converts mel spectrograms back to time-domain audio waveforms using:

- Generative Adversarial Network (GAN) architecture
- Learned inverse transformation for high-quality audio
- Pre-trained on LJSpeech dataset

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
6. HiFi-GAN (Vocoder)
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

All components are implemented in PyTorch, enabling potential fine-tuning on new data.

### 2. Pretrained Models

- Uses NVIDIA's pretrained Tacotron 2 model (LJSpeech)
- Uses state-of-the-art HiFi-GAN vocoder
- No training required for inference

### 3. Modular Design

Each component (text frontend, acoustic, vocoder) can be:

- Independently tested
- Replaced with alternatives
- Fine-tuned on new datasets

### 4. Text Normalization

Robust handling of:

- Abbreviations and contractions
- Numbers and currencies
- Punctuation and special characters
- Mixed-case and unusual formatting

## 📦 Dependencies

Required packages (see `requirements.txt`):

- `torch` - Deep learning framework
- `torchvision` - Vision utilities
- `coqui-tts` - TTS model implementations
- `g2p-en` - Grapheme-to-phoneme conversion
- `librosa` - Audio processing
- `inflect` - Number-to-word conversion
- `soundfile` - WAV file I/O

## 🎛️ Configuration

### Model Selection

To use different acoustic models, modify `acoustic.py`:

```python
# Current: NVIDIA Tacotron 2
model_name = "tts_models/en/ljspeech/tacotron2"

# Alternative options (in coqui-tts):
model_name = "tts_models/en/ljspeech/glow-tts"
model_name = "tts_models/en/ljspeech/fast_pitch"
```

### Vocoder Selection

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
