# TTS Training & Inference Examples

This directory contains example scripts for training and using the TTS (Text-to-Speech) system from scratch.

## Overview

The TTS system consists of two main components:

1. **Acoustic Model (Tacotron 2)**: Converts text/phonemes to mel spectrograms
2. **Vocoder (WaveGlow)**: Converts mel spectrograms to audio waveforms

## Quick Start

### 1. Check Installation

```bash
python quickstart_tts.py
```

This interactive script will guide you through the entire process.

### 2. Prepare Dataset

Download and extract LJSpeech dataset:

```bash
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xvjf LJSpeech-1.1.tar.bz2
```

### 3. Train Models

#### Train Acoustic Model Only

```bash
python examples/train_tts_example.py \
    --mode acoustic \
    --data_dir /path/to/LJSpeech-1.1 \
    --epochs 1000 \
    --acoustic_batch_size 32
```

#### Train Vocoder Only

```bash
python examples/train_tts_example.py \
    --mode vocoder \
    --data_dir /path/to/LJSpeech-1.1 \
    --epochs 1000 \
    --vocoder_batch_size 16
```

#### Train Both Models

```bash
python examples/train_tts_example.py \
    --mode both \
    --data_dir /path/to/LJSpeech-1.1 \
    --epochs 1000
```

### 4. Generate Speech

#### Interactive Mode

```bash
python examples/inference_tts_example.py \
    --interactive \
    --acoustic_checkpoint outputs/training/acoustic/final_model.pt \
    --vocoder_checkpoint outputs/training/vocoder/final_model.pt
```

#### Synthesize Single Text

```bash
python examples/inference_tts_example.py \
    "Hello, this is a test" \
    --acoustic_checkpoint outputs/training/acoustic/final_model.pt \
    --vocoder_checkpoint outputs/training/vocoder/final_model.pt \
    --output my_audio.wav
```

#### Demo Mode

```bash
python examples/inference_tts_example.py \
    --acoustic_checkpoint outputs/training/acoustic/final_model.pt \
    --vocoder_checkpoint outputs/training/vocoder/final_model.pt
```

## Scripts

### train_tts_example.py

**Purpose**: Train TTS models from scratch

**Usage**:

```bash
python examples/train_tts_example.py --mode [acoustic|vocoder|both] --data_dir /path/to/data
```

**Key Arguments**:

- `--mode`: Which model(s) to train (acoustic, vocoder, or both)
- `--data_dir`: Path to LJSpeech-1.1 dataset (required)
- `--output_dir`: Where to save checkpoints (default: outputs/training)
- `--epochs`: Number of training epochs (default: 1000)
- `--acoustic_batch_size`: Batch size for acoustic model (default: 32)
- `--vocoder_batch_size`: Batch size for vocoder (default: 16)
- `--acoustic_lr`: Learning rate for acoustic model (default: 1e-3)
- `--vocoder_lr`: Learning rate for vocoder (default: 2e-4)
- `--num_workers`: Number of data loading workers (default: 4)
- `--save_every`: Save checkpoint every N epochs (default: 10)

**Features**:

- ✓ Progress tracking with tqdm
- ✓ TensorBoard logging
- ✓ Checkpoint saving and resuming
- ✓ GPU detection and utilization
- ✓ Device compatibility check
- ✓ Comprehensive error handling

**Output**:

```
outputs/training/
├── acoustic/
│   ├── checkpoints_epoch_*.pt
│   ├── final_model.pt
│   └── logs/
│       └── events.out.tfevents
└── vocoder/
    ├── checkpoints_epoch_*.pt
    ├── final_model.pt
    └── logs/
        └── events.out.tfevents
```

### inference_tts_example.py

**Purpose**: Generate speech from trained models

**Usage**:

```bash
python examples/inference_tts_example.py [text] \
    --acoustic_checkpoint path/to/acoustic.pt \
    --vocoder_checkpoint path/to/vocoder.pt
```

**Key Arguments**:

- `text`: Text to synthesize (optional, required for non-interactive mode)
- `--acoustic_checkpoint`: Path to trained acoustic model (required)
- `--vocoder_checkpoint`: Path to trained vocoder (required)
- `--output`: Output audio file path (default: output.wav)
- `--interactive`: Interactive mode (read text from stdin)
- `--device`: Force device (cpu or cuda, auto-detect by default)

**Modes**:

1. **Single Text**: Synthesize one piece of text

   ```bash
   python examples/inference_tts_example.py "Hello world!" --acoustic_checkpoint ... --vocoder_checkpoint ...
   ```

2. **Interactive**: Keep generating speech from repeated user input

   ```bash
   python examples/inference_tts_example.py --interactive --acoustic_checkpoint ... --vocoder_checkpoint ...
   ```

3. **Demo**: Generate samples with predefined texts
   ```bash
   python examples/inference_tts_example.py --acoustic_checkpoint ... --vocoder_checkpoint ...
   ```

**Output**: WAV files (22.05 kHz, 16-bit PCM)

### data_utils.py (Module)

**Purpose**: Dataset validation and preprocessing

**Usage**:

```bash
# Validate dataset
python -m src.speech.data_utils --dataset_dir /path/to/LJSpeech-1.1 --validate

# Compute statistics
python -m src.speech.data_utils --dataset_dir /path/to/LJSpeech-1.1 --stats --output_stats stats.json
```

**Functions**:

- `validate_ljspeech()`: Check dataset structure and integrity
- `compute_dataset_stats()`: Generate detailed statistics

## Monitoring Training

### TensorBoard

Monitor training progress in real-time:

```bash
# Terminal 1: Start TensorBoard
tensorboard --logdir outputs/training/acoustic/logs

# Terminal 2: Start training
python examples/train_tts_example.py --mode acoustic --data_dir /path/to/data
```

Open browser to `http://localhost:6006`

**Metrics**:

- Training loss trends
- Learning rate schedule
- Mel spectrogram loss components
- Real-time loss curves

## Training Tips

### Hardware Requirements

- **GPU**: RTX 2070 or better (8GB+ VRAM)
- **RAM**: 16GB+ system memory
- **Storage**: 50GB+ free space

### Training Duration

- **Acoustic Model**: 3-5 days (RTX 3090)
- **Vocoder**: 5-7 days (RTX 3090)
- **Both**: 8-12 days

### Hyperparameter Tuning

Start with defaults, then adjust:

1. **Learning Rate**: Most important parameter
   - Too high: Unstable training
   - Too low: Slow convergence
   - Suggested: 1e-3 (acoustic), 2e-4 (vocoder)

2. **Batch Size**: Balance memory and training speed
   - Larger: Faster, more memory
   - Smaller: Slower, less memory
   - Suggested: 32 (acoustic), 16 (vocoder)

3. **Epochs**: When to stop
   - Acoustic: 200-300 epochs (loss plateaus)
   - Vocoder: 500+ epochs (audio quality)

## Troubleshooting

### Out of Memory (OOM)

Reduce batch size:

```bash
python examples/train_tts_example.py \
    --mode acoustic \
    --data_dir ... \
    --acoustic_batch_size 16  # or 8, 4
```

### Slow Training

Increase data loading workers:

```bash
python examples/train_tts_example.py \
    --mode acoustic \
    --data_dir ... \
    --num_workers 8
```

### Poor Audio Quality

1. Train longer (more epochs)
2. Check loss convergence in TensorBoard
3. Verify dataset integrity
4. Adjust learning rate

### Missing Checkpoints

Ensure output directory exists:

```bash
mkdir -p outputs/training
```

## Examples

### Complete Workflow

```bash
# 1. Download dataset
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xvjf LJSpeech-1.1.tar.bz2

# 2. Validate dataset
python -m src.speech.data_utils \
    --dataset_dir LJSpeech-1.1 \
    --validate --stats

# 3. Train models
python examples/train_tts_example.py \
    --mode both \
    --data_dir LJSpeech-1.1 \
    --output_dir outputs/my_tts \
    --epochs 300

# 4. Monitor training
tensorboard --logdir outputs/my_tts/acoustic/logs

# 5. Generate speech
python examples/inference_tts_example.py \
    "The quick brown fox jumps over the lazy dog" \
    --acoustic_checkpoint outputs/my_tts/acoustic/final_model.pt \
    --vocoder_checkpoint outputs/my_tts/vocoder/final_model.pt \
    --output output.wav
```

## Python API

### Training

```python
from src.speech.train import AcousticTrainer
from src.speech.acoustic import AcousticModel
from src.speech.dataset import get_ljspeech_dataloader
from src.speech.tokenizer import PhonemeTokenizer
import torch

# Setup
device = torch.device('cuda')
tokenizer = PhonemeTokenizer()
dataloader = get_ljspeech_dataloader('/path/to/LJSpeech-1.1', tokenizer, batch_size=32)

# Train
model = AcousticModel(device=device)
trainer = AcousticTrainer(model, dataloader, device, 'outputs/acoustic')
trainer.train(num_epochs=1000, save_every=10)
```

### Inference

```python
from src.speech.model import TTSModel

# Load trained models
model = TTSModel(
    acoustic_checkpoint='outputs/acoustic/final_model.pt',
    vocoder_checkpoint='outputs/vocoder/final_model.pt'
)

# Generate speech
model.synthesize('Hello world!', 'output.wav')
```

## References

- [Tacotron 2 Paper](https://arxiv.org/abs/1712.05884)
- [WaveGlow Paper](https://arxiv.org/abs/1811.00002)
- [LJSpeech Dataset](https://keithito.com/LJ-Speech-Dataset/)
- [Coqui TTS](https://github.com/coqui-ai/TTS)

---

_Part of Project Astrion - Neural Text-to-Speech_
