"""Simplified TTS training script that avoids library compatibility issues."""

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from pathlib import Path
import numpy as np
import json
from torch.utils.data import Dataset, DataLoader
import argparse
import sys

# Simple dataset loader that works with wav files directly
class SimpleTTSDataset(Dataset):
    """Simple dataset for TTS training."""
    
    def __init__(self, data_dir, max_samples=None, target_sample_rate=22050):
        self.data_dir = Path(data_dir)
        self.metadata_file = self.data_dir / "metadata.csv"
        self.target_sample_rate = target_sample_rate
        self.max_samples = max_samples

        if not self.metadata_file.exists():
            raise FileNotFoundError(f"metadata.csv not found in {data_dir}")

        self.samples = []
        with open(self.metadata_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 2:
                    filename = parts[0]
                    text = parts[1]
                    self.samples.append((filename, text))

        if self.max_samples is not None:
            self.samples = self.samples[: self.max_samples]

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.target_sample_rate,
            n_fft=1024,
            hop_length=256,
            win_length=1024,
            n_mels=80,
            f_min=0.0,
            f_max=8000.0,
            power=2.0,
        )

        print(f"✓ Loaded {len(self.samples)} samples from {self.metadata_file}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, text = self.samples[idx]
        wav_path = self.data_dir / "wavs" / f"{filename}.wav"

        waveform, sample_rate = torchaudio.load(str(wav_path))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sample_rate != self.target_sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, self.target_sample_rate)

        audio = waveform.squeeze(0).float()

        mel = self.mel_transform(audio.unsqueeze(0)).squeeze(0).transpose(0, 1)
        mel = torch.log(torch.clamp(mel, min=1e-5))

        text_ids = np.array([ord(c) for c in text[:100]], dtype=np.int64)

        return {
            'text_ids': text_ids,
            'audio': audio,
            'mel': mel,
            'filename': filename
        }

# Simple collate function
def collate_batch(batch):
    """Collate variable-length sequences."""
    max_text_len = max(len(sample['text_ids']) for sample in batch)
    max_audio_len = max(len(sample['audio']) for sample in batch)
    max_mel_len = max(sample['mel'].shape[0] for sample in batch)

    texts = []
    audios = []
    mels = []
    text_lengths = []
    audio_lengths = []
    mel_lengths = []

    for sample in batch:
        text_ids = sample['text_ids']
        pad_text_len = max_text_len - len(text_ids)
        padded_text = np.pad(text_ids, (0, pad_text_len), constant_values=0)
        texts.append(padded_text)
        text_lengths.append(len(text_ids))

        audio = sample['audio']
        pad_audio_len = max_audio_len - len(audio)
        padded_audio = torch.nn.functional.pad(audio, (0, pad_audio_len))
        audios.append(padded_audio)
        audio_lengths.append(len(audio))

        mel = sample['mel']
        pad_mel_len = max_mel_len - mel.shape[0]
        padded_mel = torch.nn.functional.pad(mel, (0, 0, 0, pad_mel_len))
        mels.append(padded_mel)
        mel_lengths.append(mel.shape[0])

    return {
        'text_ids': torch.from_numpy(np.array(texts, dtype=np.int64)),
        'audio': torch.stack(audios),
        'mel': torch.stack(mels),
        'text_lengths': torch.tensor(text_lengths, dtype=torch.long),
        'audio_lengths': torch.tensor(audio_lengths, dtype=torch.long),
        'mel_lengths': torch.tensor(mel_lengths, dtype=torch.long),
    }

# Simple neural network model for TTS
class SimpleTTS(nn.Module):
    """Simple TTS model for demonstration."""
    
    def __init__(self, vocab_size=256, hidden_dim=128, num_mel_bins=80):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_mel_bins = num_mel_bins
        
        # Embeddings
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        
        # Encoder (text)
        self.encoder = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        
        # Decoder (audio)
        self.decoder = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
        
        # Output projection to mel-spectrogram
        self.out_proj = nn.Linear(hidden_dim, num_mel_bins)
        
    def forward(self, text_ids, mel_lengths=None):
        """Forward pass."""
        embedded = self.embed(text_ids)
        encoded, _ = self.encoder(embedded)

        max_mel_len = int(mel_lengths.max().item()) if mel_lengths is not None else 100

        decoded = encoded[:, 0:1, :].repeat(1, max_mel_len, 1)
        dec_out, _ = self.decoder(decoded)

        mel_output = self.out_proj(dec_out)
        return mel_output

def train():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Simple TTS Training')
    parser.add_argument('--data_dir', type=str, default='LJSpeech-1.1', 
                       help='Path to dataset')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--max_samples', type=int, default=2000,
                       help='Limit samples for quicker training (default: 2000)')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("SIMPLE TTS TRAINING")
    print("=" * 70)
    print(f"Data directory: {args.data_dir}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Device: {args.device}")
    print(f"Max samples: {args.max_samples}")
    
    print("\n📦 Loading dataset...")
    dataset = SimpleTTSDataset(args.data_dir, max_samples=args.max_samples)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=0
    )
    
    # Create model
    print("🧠 Creating model...")
    model = SimpleTTS(vocab_size=256, hidden_dim=128, num_mel_bins=80)
    model = model.to(args.device)
    
    # Optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    history = {
        "epoch": [],
        "mse_loss": [],
        "mae": [],
        "rmse": [],
        "accuracy_proxy": [],
    }
    
    # Training loop
    print(f"\n🚀 Starting training for {args.epochs} epochs...\n")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        total_mae = 0
        total_rmse = 0
        total_acc = 0
        num_batches = 0
        
        for batch_idx, batch in enumerate(dataloader):
            text_ids = batch['text_ids'].to(args.device)
            mel_targets = batch['mel'].to(args.device)
            mel_lengths = batch['mel_lengths'].to(args.device)

            mel_output = model(text_ids, mel_lengths)

            mask = (
                torch.arange(mel_output.size(1), device=args.device)
                .unsqueeze(0)
                .unsqueeze(-1)
                < mel_lengths.unsqueeze(1).unsqueeze(2)
            ).float()

            diff = (mel_output - mel_targets) * mask
            valid_count = mask.sum().clamp_min(1.0)
            mse = (diff.pow(2).sum() / valid_count)
            mae = (diff.abs().sum() / valid_count)
            rmse = torch.sqrt(mse + 1e-8)

            target_abs_mean = ((mel_targets.abs() * mask).sum() / valid_count)
            acc_proxy = torch.clamp(1.0 - (mae / (target_abs_mean + 1e-6)), min=0.0, max=1.0)

            loss = mse

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += mse.item()
            total_mae += mae.item()
            total_rmse += rmse.item()
            total_acc += acc_proxy.item()
            num_batches += 1

            if (batch_idx + 1) % 20 == 0:
                print(f"Epoch {epoch + 1}/{args.epochs}, Batch {batch_idx + 1}/{len(dataloader)}, "
                      f"Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        avg_mae = total_mae / num_batches
        avg_rmse = total_rmse / num_batches
        avg_acc = total_acc / num_batches

        history["epoch"].append(epoch + 1)
        history["mse_loss"].append(avg_loss)
        history["mae"].append(avg_mae)
        history["rmse"].append(avg_rmse)
        history["accuracy_proxy"].append(avg_acc)

        print(
            f"\nEpoch {epoch + 1} - MSE: {avg_loss:.4f} | MAE: {avg_mae:.4f} | "
            f"RMSE: {avg_rmse:.4f} | Acc: {avg_acc:.4f}\n"
        )
    
    # Save model
    output_dir = Path("outputs/simple_tts")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.pt"
    torch.save(model.state_dict(), model_path)
    print(f"✓ Model saved to {model_path}")

    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "simple_tts_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "max_samples": args.max_samples,
                    "device": args.device,
                },
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"✓ Metrics saved to {metrics_path}")
    
    print("\n" + "=" * 70)
    print("✓ TRAINING COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    train()
