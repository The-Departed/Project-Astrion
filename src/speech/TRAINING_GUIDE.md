# Training Guide: TTS Models from Scratch

This guide walks you through training Tacotron 2 and WaveGlow models from scratch on the LJSpeech dataset.

## 📋 Prerequisites

### Hardware Requirements

- **GPU**: NVIDIA GPU with at least 8 GB VRAM (RTX 2070 or better recommended)
- **RAM**: At least 16 GB system RAM
- **Storage**: ~50 GB free space (dataset + checkpoints)

### Software Requirements

- Python 3.8+
- CUDA 11.0+ (for GPU training)
- PyTorch 1.10+ with CUDA support

## 📥 Dataset Setup

### 1. Download LJSpeech Dataset

```bash
# Download the dataset (2.6 GB)
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2

# Extract
tar -xvjf LJSpeech-1.1.tar.bz2
```

### 2. Verify Dataset Structure

```
LJSpeech-1.1/
├── metadata.csv          # 13,100 text transcripts
└── wavs/                 # 13,100 audio files
    ├── LJ001-0001.wav
    ├── LJ001-0002.wav
    └── ...
```

### 3. Dataset Statistics

- **Total Clips**: 13,100
- **Total Duration**: ~24 hours
- **Sample Rate**: 22,050 Hz
- **Speaker**: Single female speaker
- **Format**: 16-bit PCM WAV

## 🚀 Training Steps

### Step 1: Install Dependencies

```bash
# Install PyTorch with CUDA (check pytorch.org for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt
```

### Step 2: Train Acoustic Model (Tacotron 2)

Train the Tacotron 2 acoustic model:

```bash
python -m src.speech.train \
    --model acoustic \
    --data_dir /path/to/LJSpeech-1.1 \
    --output_dir outputs/training/acoustic \
    --epochs 1000 \
    --batch_size 32 \
    --lr 1e-3 \
    --num_workers 4 \
    --save_every 10
```

**Training Parameters Explained**:

- `--model acoustic`: Train only the acoustic model
- `--data_dir`: Path to LJSpeech-1.1 directory
- `--output_dir`: Where to save checkpoints and logs
- `--epochs`: Total training epochs (200-300 epochs usually sufficient)
- `--batch_size`: Batch size (reduce if out of memory)
- `--lr`: Learning rate (1e-3 is standard for Tacotron 2)
- `--num_workers`: Data loading threads
- `--save_every`: Save checkpoint every N epochs

**Expected Results**:

- Training time: ~3-5 days on RTX 3090
- Final loss: ~0.3-0.5 (L1 loss on mel spectrograms)
- Checkpoints saved every 10 epochs

### Step 3: Train Vocoder (WaveGlow)

Train the WaveGlow vocoder:

```bash
python -m src.speech.train \
    --model vocoder \
    --data_dir /path/to/LJSpeech-1.1 \
    --output_dir outputs/training/vocoder \
    --epochs 1000 \
    --batch_size 16 \
    --lr 2e-4 \
    --num_workers 4 \
    --save_every 10
```

**Training Parameters Explained**:

- `--batch_size 16`: Smaller batch size (vocoder uses more memory)
- `--lr 2e-4`: Lower learning rate for stable training

**Expected Results**:

- Training time: ~5-7 days on RTX 3090
- Checkpoints saved every 10 epochs

### Step 4: Train Both Models Sequentially

Alternatively, train both models in sequence:

```bash
python -m src.speech.train \
    --model both \
    --data_dir /path/to/LJSpeech-1.1 \
    --output_dir outputs/training \
    --epochs 1000 \
    --batch_size 32 \
    --lr 1e-3
```

## 📊 Monitoring Training

### TensorBoard

Monitor training progress in real-time:

```bash
# For acoustic model
tensorboard --logdir outputs/training/acoustic/logs

# For vocoder
tensorboard --logdir outputs/training/vocoder/logs
```

Open your browser to `http://localhost:6006` to view:

- Loss curves
- Learning rate schedules
- Gradient norms
- Sample outputs (if implemented)

### Checkpoints

Checkpoints are saved periodically:

```
outputs/training/acoustic/
├── checkpoint_epoch_10.pt
├── checkpoint_epoch_20.pt
├── ...
├── final_model.pt
└── logs/
    └── events.out.tfevents...
```

## 🎯 Using Trained Models

### Inference with Trained Checkpoints

After training, use your models for inference:

```python
from src.speech.model import TTSModel

# Load your trained models
model = TTSModel(
    acoustic_checkpoint="outputs/training/acoustic/final_model.pt",
    vocoder_checkpoint="outputs/training/vocoder/final_model.pt"
)

# Generate speech
model.synthesize("Hello world from my trained model!", "output.wav")
```

### Command-Line Inference

```bash
python -m src.speech.inference \
    "Your text here" \
    --acoustic_checkpoint outputs/training/acoustic/final_model.pt \
    --vocoder_checkpoint outputs/training/vocoder/final_model.pt \
    --output myaudio.wav
```

## 🔧 Troubleshooting

### Out of Memory Errors

If you encounter GPU out-of-memory errors:

1. **Reduce batch size**:

   ```bash
   --batch_size 16  # or 8, 4
   ```

2. **Enable gradient checkpointing** (if implemented)

3. **Use mixed precision training** (if implemented)

### Slow Training

If training is too slow:

1. **Use more data loading workers**:

   ```bash
   --num_workers 8
   ```

2. **Enable pinned memory** (already enabled in dataset.py)

3. **Use faster storage** (SSD preferred over HDD)

### Poor Audio Quality

If generated audio quality is poor:

1. **Train longer**: Try at least 200-300 epochs
2. **Check loss convergence**: Ensure loss is decreasing
3. **Verify dataset**: Make sure LJSpeech extracted correctly
4. **Adjust learning rate**: Try `--lr 5e-4` or `--lr 2e-3`

## 📈 Training Tips

### When to Stop Training

- **Acoustic Model**: Stop when validation loss plateaus (typically 200-300 epochs)
- **Vocoder**: Stop when audio quality sounds natural (typically 500+ epochs)

### Checkpointing Strategy

- Save checkpoints every 10-20 epochs during early training
- Save every 50 epochs during late training
- Always keep the last 5 checkpoints in case of overfitting

### Hyperparameter Tuning

Start with default parameters, then adjust:

1. **Learning rate**: Most important hyperparameter
   - Too high: Training unstable
   - Too low: Training too slow

2. **Batch size**: Balance between memory and training speed
   - Larger: Faster training, more memory
   - Smaller: Slower training, less memory

3. **Optimizer**: Adam works well for both models

## 📚 Additional Resources

- [Tacotron 2 Paper](https://arxiv.org/abs/1712.05884)
- [WaveGlow Paper](https://arxiv.org/abs/1811.00002)
- [LJSpeech Dataset](https://keithito.com/LJ-Speech-Dataset/)
- [TTS Training Best Practices](https://github.com/coqui-ai/TTS)

## 🤝 Support

If you encounter issues:

1. Check the error message in terminal
2. Review TensorBoard logs
3. Verify dataset structure and integrity
4. Check GPU memory usage: `nvidia-smi`
5. Ensure CUDA and PyTorch versions are compatible

---

_Part of Project Astrion - Neural Text-to-Speech Training_
