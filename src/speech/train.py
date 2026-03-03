"""
Training script for TTS system from scratch.

Trains both Tacotron 2 (acoustic model) and WaveGlow (vocoder) from scratch
on the LJSpeech dataset.

Usage:
    # Train acoustic model (Tacotron 2)
    python train.py --model acoustic --data_dir /path/to/LJSpeech-1.1
    
    # Train vocoder (WaveGlow)
    python train.py --model vocoder --data_dir /path/to/LJSpeech-1.1
    
    # Train both sequentially
    python train.py --model both --data_dir /path/to/LJSpeech-1.1
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import argparse
from pathlib import Path
from tqdm import tqdm
import os

from .acoustic import AcousticModel
from .vocoder import Vocoder
from .tokenizer import PhonemeTokenizer
from .dataset import get_ljspeech_dataloader


class AcousticTrainer:
    """Trainer for Tacotron 2 acoustic model."""
    
    def __init__(self, model, dataloader, device, output_dir, lr=1e-3):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        
        # Loss functions
        self.mel_criterion = nn.L1Loss()
        self.postnet_criterion = nn.L1Loss()
        
        # Tensorboard
        self.writer = SummaryWriter(self.output_dir / "logs")
        
        self.global_step = 0
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.dataloader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            phoneme_ids = batch['phoneme_ids'].to(self.device)
            mel_targets = batch['mel'].to(self.device)
            text_lengths = batch['text_lengths'].to(self.device)
            mel_lengths = batch['mel_lengths'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model.forward(phoneme_ids, mel_targets, training=True)
            
            # Compute losses
            mel_outputs = outputs.get('model_outputs', outputs.get('mel_outputs'))
            mel_outputs_postnet = outputs.get('mel_outputs_postnet', mel_outputs)
            
            mel_loss = self.mel_criterion(mel_outputs, mel_targets)
            postnet_loss = self.postnet_criterion(mel_outputs_postnet, mel_targets)
            
            loss = mel_loss + postnet_loss
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Logging
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
            if self.global_step % 100 == 0:
                self.writer.add_scalar('Loss/train', loss.item(), self.global_step)
                self.writer.add_scalar('Loss/mel', mel_loss.item(), self.global_step)
                self.writer.add_scalar('Loss/postnet', postnet_loss.item(), self.global_step)
            
            self.global_step += 1
        
        avg_loss = total_loss / len(self.dataloader)
        return avg_loss
    
    def save_checkpoint(self, epoch, loss):
        """Save training checkpoint."""
        checkpoint_path = self.output_dir / f"checkpoint_epoch_{epoch}.pt"
        self.model.save_checkpoint(checkpoint_path)
        
        # Also save optimizer state
        torch.save({
            'epoch': epoch,
            'global_step': self.global_step,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss
        }, self.output_dir / f"training_state_epoch_{epoch}.pt")
    
    def train(self, num_epochs, save_every=10):
        """Full training loop."""
        print(f"\n{'='*70}")
        print("Training Tacotron 2 Acoustic Model from Scratch")
        print(f"{'='*70}")
        print(f"Device: {self.device}")
        print(f"Output directory: {self.output_dir}")
        print(f"Number of epochs: {num_epochs}")
        print(f"{'='*70}\n")
        
        for epoch in range(1, num_epochs + 1):
            avg_loss = self.train_epoch(epoch)
            
            print(f"\nEpoch {epoch}/{num_epochs} - Average Loss: {avg_loss:.4f}")
            
            # Update learning rate
            self.scheduler.step(avg_loss)
            
            # Save checkpoint
            if epoch % save_every == 0:
                self.save_checkpoint(epoch, avg_loss)
                print(f"✓ Checkpoint saved at epoch {epoch}")
        
        # Save final model
        final_path = self.output_dir / "final_model.pt"
        self.model.save_checkpoint(final_path)
        print(f"\n✓ Training complete! Final model saved to: {final_path}")
        self.writer.close()


class VocoderTrainer:
    """Trainer for WaveGlow vocoder."""
    
    def __init__(self, model, dataloader, device, output_dir, lr=2e-4):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=200000, gamma=0.5
        )
        
        # Tensorboard
        self.writer = SummaryWriter(self.output_dir / "logs")
        
        self.global_step = 0
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.dataloader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            mel = batch['mel'].to(self.device)
            audio = batch['audio'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model.forward(mel, audio, training=True)
            
            # Get loss
            if isinstance(outputs, dict):
                loss = outputs.get('loss', outputs.get('model_outputs'))
            else:
                loss = outputs
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Logging
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
            if self.global_step % 100 == 0:
                self.writer.add_scalar('Loss/train', loss.item(), self.global_step)
            
            self.global_step += 1
        
        avg_loss = total_loss / len(self.dataloader)
        return avg_loss
    
    def save_checkpoint(self, epoch, loss):
        """Save training checkpoint."""
        checkpoint_path = self.output_dir / f"checkpoint_epoch_{epoch}.pt"
        self.model.save_checkpoint(checkpoint_path)
        
        # Also save optimizer state
        torch.save({
            'epoch': epoch,
            'global_step': self.global_step,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss
        }, self.output_dir / f"training_state_epoch_{epoch}.pt")
    
    def train(self, num_epochs, save_every=10):
        """Full training loop."""
        print(f"\n{'='*70}")
        print("Training WaveGlow Vocoder from Scratch")
        print(f"{'='*70}")
        print(f"Device: {self.device}")
        print(f"Output directory: {self.output_dir}")
        print(f"Number of epochs: {num_epochs}")
        print(f"{'='*70}\n")
        
        for epoch in range(1, num_epochs + 1):
            avg_loss = self.train_epoch(epoch)
            
            print(f"\nEpoch {epoch}/{num_epochs} - Average Loss: {avg_loss:.4f}")
            
            # Save checkpoint
            if epoch % save_every == 0:
                self.save_checkpoint(epoch, avg_loss)
                print(f"✓ Checkpoint saved at epoch {epoch}")
        
        # Save final model
        final_path = self.output_dir / "final_model.pt"
        self.model.save_checkpoint(final_path)
        print(f"\n✓ Training complete! Final model saved to: {final_path}")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train TTS models from scratch')
    parser.add_argument('--model', type=str, choices=['acoustic', 'vocoder', 'both'], 
                       required=True, help='Which model to train')
    parser.add_argument('--data_dir', type=str, required=True, 
                       help='Path to LJSpeech-1.1 dataset directory')
    parser.add_argument('--output_dir', type=str, default='outputs/training',
                       help='Output directory for checkpoints and logs')
    parser.add_argument('--epochs', type=int, default=1000,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--save_every', type=int, default=10,
                       help='Save checkpoint every N epochs')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize tokenizer (needed for both models)
    tokenizer = PhonemeTokenizer()
    
    # Create dataloader
    print(f"Loading LJSpeech dataset from: {args.data_dir}")
    dataloader = get_ljspeech_dataloader(
        root_dir=args.data_dir,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    if args.model == 'acoustic' or args.model == 'both':
        # Train acoustic model (Tacotron 2)
        acoustic_model = AcousticModel(device=device)
        acoustic_trainer = AcousticTrainer(
            model=acoustic_model,
            dataloader=dataloader,
            device=device,
            output_dir=Path(args.output_dir) / "acoustic",
            lr=args.lr
        )
        acoustic_trainer.train(num_epochs=args.epochs, save_every=args.save_every)
    
    if args.model == 'vocoder' or args.model == 'both':
        # Train vocoder (WaveGlow)
        vocoder_model = Vocoder(device=device)
        vocoder_trainer = VocoderTrainer(
            model=vocoder_model,
            dataloader=dataloader,
            device=device,
            output_dir=Path(args.output_dir) / "vocoder",
            lr=args.lr
        )
        vocoder_trainer.train(num_epochs=args.epochs, save_every=args.save_every)


if __name__ == "__main__":
    main()

