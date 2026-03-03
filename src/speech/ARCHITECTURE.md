# Two-Stage Neural TTS Pipeline Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│           PROJECT ASTRION: NEURAL TEXT-TO-SPEECH PIPELINE              │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘

                                    Input
                                      │
                                      ▼
                    ┌──────────────────────────────┐
                    │                              │
                    │  1. TEXT FRONTEND            │
                    │  NVIDIA English Cleaners     │
                    │                              │
                    │  • Expand abbreviations      │
                    │  • Expand numbers            │
                    │  • Normalize punctuation     │
                    │  • Remove special symbols    │
                    │                              │
                    └──────────────────────────────┘
                                      │
                                      ▼
                    ┌──────────────────────────────┐
                    │                              │
                    │  2. G2P CONVERSION           │
                    │  Grapheme-to-Phoneme         │
                    │                              │
                    │  "hello" → ["HH", "AH0"...] │
                    │                              │
                    └──────────────────────────────┘
                                      │
                                      ▼
                    ┌──────────────────────────────┐
                    │                              │
                    │  3. ACOUSTIC MODEL           │
                    │  NVIDIA Tacotron 2           │
                    │                              │
                    │  Input:  Phoneme sequences   │
                    │  Output: Mel Spectrograms    │
                    │                              │
                    │  "Attention-based            │
                    │   Seq2Seq Modeling"          │
                    │                              │
                    └──────────────────────────────┘
                                      │
                                      ▼
                    ┌──────────────────────────────┐
                    │                              │
                    │  4. VOCODER                  │
                    │  NVIDIA WaveGlow             │
                    │                              │
                    │  Input:  Mel Spectrograms    │
                    │  Output: Audio Waveform      │
                    │                              │
                    │  "Flow-based w/ Invertible   │
                    │   Transformations"           │
                    │                              │
                    └──────────────────────────────┘
                                      │
                                      ▼
                                   Output
                               (audio.wav)
```

## Detailed Component Architecture

### 1. Text Frontend (NVIDIA English Cleaners)

```
Raw Text Input
    │
    ├─► [Lowercase]           "DR. SMITH" → "dr. smith"
    │
    ├─► [Expand Abbreviations] "dr." → "doctor"
    │
    ├─► [Expand Numbers]      "5" → "five"
    │
    ├─► [Expand Punctuation]  "!" → "exclamation mark"
    │
    ├─► [Remove Symbols]      "$100" → "100"
    │
    └─► Normalized Text       (Standardized for TTS)
```

### 2. Acoustic Model: NVIDIA Tacotron 2

```
┌─────────────────────────────────────────────────────┐
│              TACOTRON 2 ARCHITECTURE                │
└─────────────────────────────────────────────────────┘

Input Phonemes
    │
    ▼
┌─────────────────┐
│ ENCODER         │   (Extract linguistic features)
│ - Embeddings    │
│ - Conv Layers   │
│ - BiLSTM        │
└─────────────────┘
    │
    ▼
┌─────────────────────────────┐
│ ATTENTION MECHANISM         │   (Align text to speech)
│ Bahdanau-style Attention    │
└─────────────────────────────┘
    │
    ▼
┌─────────────────┐
│ DECODER         │   (Generate mel spectrograms)
│ - LSTM          │
│ - Autoregressive│
│ - Stopnet       │
└─────────────────┘
    │
    ▼
Mel Spectrogram
(80 frequency bins × Time steps)
```

### 3. Vocoder: NVIDIA WaveGlow

```
Mel Spectrogram [1 × T_mel × 80]
    │
    ▼
┌──────────────────────────────┐
│  WAVEGLOW GENERATOR          │
│  - Invertible 1x1 Conv       │
│  - Coupling Layers           │
│  - Gaussian Sampling         │
└──────────────────────────────┘
    │
    ▼
Audio Waveform [1 × T_audio]
(22.05 kHz PCM)
```

**Key Features**:

- **Flow-based generative model**: Uses invertible transformations to map mel spectrograms to audio
- **Gaussian sampling**: Generates audio through learned Gaussian distributions
- **Parallel synthesis**: Can generate entire waveform in parallel (faster than autoregressive)
- **Invertible transformations**: Bidirectional mapping between mel and audio domains
- Combines Glow architecture with WaveNet-style audio modeling

## Data Flow with Tensor Shapes

```
Text: "Hello world"
    │
    ▼ [Text Frontend]
Normalized: "hello world"
    │
    ▼ [G2P]
Phonemes: ["HH", "AH0", "L", "OW1", " ", "W", "ER1", "L", "D"]
    │
    ▼ [Tokenizer]
Token IDs: [[15, 32, 8, 21, 0, 45, 28, 8, 12]]
Shape: [1, 9]
    │
    ▼ [Tacotron 2 - Acoustic Model]
Mel Spectrogram:
    Shape: [1, 128, 80]
    (1 batch, ~0.6s speech, 80 mel bins)
    │
    ▼ [WaveGlow - Vocoder]
Audio Waveform:
    Shape: [1, 32768]
    (1 sample @ 22.05 kHz → ~1.5s audio)
    │
    ▼
Output: "hello_world.wav" (22.05 kHz)
```

## Key Parameters

| Component         | Parameter                | Value                   |
| ----------------- | ------------------------ | ----------------------- |
| **Tacotron 2**    | Encoder output dimension | 256                     |
|                   | Decoder output dimension | 256                     |
|                   | Attention hidden dim     | 128                     |
|                   | Number of mel bins       | 80                      |
|                   | Mel frame length         | 1024 samples            |
|                   | Mel frame hop            | 256 samples             |
| **Training Data** | Dataset                  | LJSpeech                |
|                   | Sample rate              | 22.05 kHz               |
|                   | Duration                 | ~24 hours               |
|                   | Speaker                  | Single speaker (female) |

## Processing Pipeline Diagram

```
                    ┌────────────────────────┐
                    │ Text Input              │
                    │ "Dr. Smith, how are y?" │
                    └────────────────────────┘
                                │
                ┌───────────────┴────────────────┐
                │                                │
                ▼                                ▼
    ┌─────────────────────┐       ┌──────────────────────┐
    │ Text Frontend       │       │ Normalization Rules  │
    │ NVIDIA Cleaners     │◄──────│ - Expand "Dr."       │
    │                     │       │ - Expand numbers     │
    │ ↓↓↓                 │       │ - Clean punctuation  │
    │ "doctor smith how"  │       └──────────────────────┘
    └────────┬────────────┘
             │
             ▼
    ┌─────────────────────┐
    │ Grapheme-to-Phoneme │
    │ (G2P)               │
    │ g2p-en library      │
    │                     │
    │ ↓↓↓                 │
    │ [HH, AH, L, ...]    │
    └────────┬────────────┘
             │
             ▼
    ┌─────────────────────┐
    │ Tokenizer           │
    │                     │
    │ Phoneme → Token ID  │
    │                     │
    │ ↓↓↓                 │
    │ [15, 32, 8, ...]    │
    │ shape: [1, 15]      │
    └────────┬────────────┘
             │
             ▼
    ┌─────────────────────────────────────┐
    │ ACOUSTIC MODEL                      │
    │ NVIDIA Tacotron 2                   │
    │                                     │
    │ ✓ Attention-based Seq2Seq           │
    │ ✓ Trained on LJSpeech 22.05 kHz     │
    │ ✓ Autoregressive mel prediction     │
    │                                     │
    │ ↓↓↓                                 │
    │ Mel Spectrogram                     │
    │ shape: [1, 128, 80]                 │
    │ (~0.6 seconds of speech)            │
    └────────┬────────────────────────────┘
             │
             ▼
    ┌─────────────────────────────────────┐
    │ VOCODER                             │
    │ NVIDIA WaveGlow                     │
    │                                     │
    │ ✓ Flow-based synthesis               │
    │ ✓ Invertible transformations         │
    │ ✓ Gaussian sampling                  │
    │ ✓ 22.05 kHz output                  │
    │                                     │
    │ ↓↓↓                                 │
    │ Audio Waveform                      │
    │ shape: [1, 32768]                   │
    │ (~1.5 seconds audio @ 22.05 kHz)    │
    └────────┬────────────────────────────┘
             │
             ▼
    ┌────────────────────┐
    │ Output Audio File  │
    │ "output.wav"       │
    │ 22.05 kHz PCM      │
    └────────────────────┘
```

## Module Dependencies

```
model.py (Main Interface)
    ├── text_frontend.py (Text Normalization)
    │   └── inflect (Number conversion)
    │
    ├── g2p.py (Grapheme-to-Phoneme)
    │   └── g2p_en library
    │
    ├── tokenizer.py (Phoneme Tokenization)
    │
    ├── acoustic.py (Tacotron 2 Model) ⭐
    │   └── TTS.tts.models.tacotron2
    │
    ├── vocoder.py (WaveGlow)
    │   └── TTS.vocoder.models.wavegrad
    │
    └── utils.py (Audio I/O)
        └── soundfile, librosa, scipy
```

## Performance Characteristics

| Metric                 | Value                                    |
| ---------------------- | ---------------------------------------- |
| **Inference Speed**    | ~1-2 sec for 10 sec speech (GPU)         |
| **GPU Memory**         | ~2 GB VRAM (inference), ~8 GB (training) |
| **Output Quality**     | 22.05 kHz PCM, 16-bit                    |
| **Maximum Batch Size** | 1 (inference), 32 (training)             |
| **Typical Latency**    | 0.5-2 seconds per utterance              |

## Training from Scratch

### Dataset Requirements

- **LJSpeech Dataset**: 13,100 audio clips, ~24 hours total
- **Sample Rate**: 22.05 kHz
- **Speaker**: Single female speaker
- **Download**: https://keithito.com/LJ-Speech-Dataset/

### Training Pipeline

```
1. Data Loading (dataset.py)
   ├── Load audio + text pairs
   ├── Compute mel spectrograms
   └── Convert text to phonemes

2. Acoustic Model Training (train.py)
   ├── Tacotron 2 from scratch
   ├── Epochs: 1000 (200-300 for good results)
   ├── Batch Size: 32
   └── Loss: L1 on mel spectrograms

3. Vocoder Training (train.py)
   ├── WaveGlow from scratch
   ├── Epochs: 1000
   ├── Batch Size: 16
   └── Loss: Flow-based likelihood

4. Inference (model.py)
   └── Load trained checkpoints
```

### Training Commands

```bash
# Train acoustic model
python -m src.speech.train --model acoustic --data_dir /path/to/LJSpeech-1.1

# Train vocoder
python -m src.speech.train --model vocoder --data_dir /path/to/LJSpeech-1.1

# Train both
python -m src.speech.train --model both --data_dir /path/to/LJSpeech-1.1
```

### Monitoring Training

```bash
tensorboard --logdir outputs/training/acoustic/logs
tensorboard --logdir outputs/training/vocoder/logs
```

## Key Features

1. ✅ **Training from Scratch**: Full control over model training
2. ✅ **Tacotron 2 Architecture**: Attention-based sequence-to-sequence modeling
3. ✅ **WaveGlow Vocoder**: Flow-based neural vocoder with invertible transformations
4. ✅ **Text Frontend**: Proper text normalization for better pronunciation
5. ✅ **Enhanced Documentation**: Full architecture, training, and usage docs
6. ✅ **Better Error Handling**: Improved logging and debugging
7. ✅ **Modular Design**: Easy to swap components, train, or fine-tune

---

_Part of Project Astrion - Neuro-Symbolic Vision & Commonsense Reasoning_
