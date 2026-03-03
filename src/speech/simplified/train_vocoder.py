"""Train vocoder to convert mel spectrograms to audio."""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import numpy as np
import json
from torch.utils.data import DataLoader
import argparse
import sys

# Import models
sys.path.insert(0, str(Path(__file__).parent))
from simple_train import SimpleTTSDataset, collate_batch
from vocoder import SimpleVocoder

def train_vocoder():
    """Train vocoder model."""
    
    parser = argparse.ArgumentParser(description='Train Vocoder')
    parser.add_argument('--data_dir', type=str, default='LJSpeech-1.1',
                       help='Path to dataset')
    parser.add_argument('--epochs', type=int, default=50,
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
    print("VOCODER TRAINING")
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

    # Create vocoder model
    print("🧠 Creating vocoder model...")
    vocoder = SimpleVocoder(num_mel_bins=80, hidden_dim=128)
    vocoder = vocoder.to(args.device)
    
    # Optimizer and loss
    optimizer = optim.Adam(vocoder.parameters(), lr=args.lr)

    history = {
        "epoch": [],
        "l1_loss": [],
        "rmse": [],
        "snr_db": [],
        "accuracy_proxy": [],
    }
    
    # Training loop
    print(f"\n🚀 Starting vocoder training for {args.epochs} epochs...\n")
    
    for epoch in range(args.epochs):
        vocoder.train()
        total_loss = 0
        total_rmse = 0
        total_snr = 0
        total_acc = 0
        num_batches = 0
        
        for batch_idx, batch in enumerate(dataloader):
            mel_spectrogram = batch['mel'].to(args.device)
            audio = batch['audio'].to(args.device)

            mel_len = mel_spectrogram.shape[1]
            audio_target = torch.nn.functional.adaptive_avg_pool1d(
                audio.unsqueeze(1), mel_len
            ).squeeze(1)

            audio_pred = vocoder(mel_spectrogram)

            diff = audio_pred - audio_target
            l1 = diff.abs().mean()
            mse = diff.pow(2).mean()
            rmse = torch.sqrt(mse + 1e-8)

            signal_power = audio_target.pow(2).mean()
            noise_power = diff.pow(2).mean() + 1e-8
            snr_db = 10.0 * torch.log10((signal_power + 1e-8) / noise_power)

            acc_proxy = 1.0 / (1.0 + (l1 * 1000.0))

            loss = l1

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vocoder.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += l1.item()
            total_rmse += rmse.item()
            total_snr += snr_db.item()
            total_acc += acc_proxy.item()
            num_batches += 1

            if (batch_idx + 1) % 20 == 0:
                print(f"Epoch {epoch + 1}/{args.epochs}, Batch {batch_idx + 1}/{len(dataloader)}, "
                      f"Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        avg_rmse = total_rmse / num_batches
        avg_snr = total_snr / num_batches
        avg_acc = total_acc / num_batches

        history["epoch"].append(epoch + 1)
        history["l1_loss"].append(avg_loss)
        history["rmse"].append(avg_rmse)
        history["snr_db"].append(avg_snr)
        history["accuracy_proxy"].append(avg_acc)

        print(
            f"\nEpoch {epoch + 1} - L1: {avg_loss:.4f} | RMSE: {avg_rmse:.4f} | "
            f"SNR: {avg_snr:.2f} dB | Acc: {avg_acc:.4f}\n"
        )
    
    # Save vocoder model
    output_dir = Path("outputs/simple_tts")
    output_dir.mkdir(parents=True, exist_ok=True)
    vocoder_path = output_dir / "vocoder.pt"
    torch.save(vocoder.state_dict(), vocoder_path)
    print(f"✓ Vocoder model saved to {vocoder_path}")

    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "vocoder_metrics.json"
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
    print("✓ VOCODER TRAINING COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    train_vocoder()
