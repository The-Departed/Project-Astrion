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
                    │  HiFi-GAN Neural Vocoder     │
                    │                              │
                    │  Input:  Mel Spectrograms    │
                    │  Output: Audio Waveform      │
                    │                              │
                    │  "GAN-based Transform"       │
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

### 3. Vocoder: HiFi-GAN

```
Mel Spectrogram [1 × T_mel × 80]
    │
    ▼
┌──────────────────────────────┐
│  HiFi-GAN GENERATOR          │
│  - Transposed Convolutions   │
│  - Residual Blocks           │
│  - Invertible Transform      │
└──────────────────────────────┘
    │
    ▼
Audio Waveform [1 × T_audio]
(22.05 kHz PCM)
```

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
    ▼ [HiFi-GAN - Vocoder]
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
    │ HiFi-GAN Neural Vocoder             │
    │                                     │
    │ ✓ GAN-based synthesis               │
    │ ✓ High-fidelity reconstruction      │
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
    ├── vocoder.py (HiFi-GAN)
    │   └── TTS.vocoder.models.gan
    │
    └── utils.py (Audio I/O)
        └── soundfile, librosa, scipy
```

## Performance Characteristics

| Metric                 | Value                            |
| ---------------------- | -------------------------------- |
| **Inference Speed**    | ~1-2 sec for 10 sec speech (GPU) |
| **GPU Memory**         | ~2 GB VRAM                       |
| **Output Quality**     | 22.05 kHz PCM, 16-bit            |
| **Maximum Batch Size** | 1 (single sample)                |
| **Typical Latency**    | 0.5-2 seconds per utterance      |

## Key Improvements in This Version

1. ✅ **Upgraded to Tacotron 2**: More robust than Glow-TTS for attention-based synthesis
2. ✅ **Text Frontend**: Proper text normalization for better pronunciation
3. ✅ **Enhanced Documentation**: Full architecture and usage docs
4. ✅ **Better Error Handling**: Improved logging and debugging
5. ✅ **Modular Design**: Easy to swap components or fine-tune

---

_Part of Project Astrion - Neuro-Symbolic Vision & Commonsense Reasoning_
