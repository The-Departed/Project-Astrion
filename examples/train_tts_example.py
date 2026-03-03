"""
Example training script for TTS models from scratch.

This script demonstrates how to set up and run training for both
acoustic model (Tacotron 2) and vocoder (WaveGlow).

Usage:
    # Train acoustic model
    python examples/train_tts_example.py --mode acoustic --data_dir /path/to/LJSpeech-1.1
    
    # Train vocoder
    python examples/train_tts_example.py --mode vocoder --data_dir /path/to/LJSpeech-1.1
    
    # Train both
    python examples/train_tts_example.py --mode both --data_dir /path/to/LJSpeech-1.1
"""

import torch
import argparse
from pathlib import Path
import sys
import os

# Add src to path so imports work
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.speech.train import AcousticTrainer, VocoderTrainer
from src.speech.acoustic import AcousticModel
from src.speech.vocoder import Vocoder
from src.speech.tokenizer import PhonemeTokenizer
from src.speech.dataset import get_ljspeech_dataloader


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train TTS models from scratch')
    parser.add_argument('--mode', type=str, choices=['acoustic', 'vocoder', 'both'], 
                       default='both', help='Which model to train')
    parser.add_argument('--data_dir', type=str, required=True, 
                       help='Path to LJSpeech-1.1 dataset')
    parser.add_argument('--output_dir', type=str, default='outputs/training',
                       help='Output directory for checkpoints')
    parser.add_argument('--epochs', type=int, default=1000,
                       help='Number of epochs (default: 1000)')
    parser.add_argument('--acoustic_batch_size', type=int, default=32,
                       help='Acoustic model batch size (default: 32)')
    parser.add_argument('--vocoder_batch_size', type=int, default=16,
                       help='Vocoder batch size (default: 16)')
    parser.add_argument('--acoustic_lr', type=float, default=1e-3,
                       help='Acoustic model learning rate (default: 1e-3)')
    parser.add_argument('--vocoder_lr', type=float, default=2e-4,
                       help='Vocoder learning rate (default: 2e-4)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--save_every', type=int, default=10,
                       help='Save checkpoint every N epochs')
    parser.add_argument('--resume_acoustic', type=str, default=None,
                       help='Resume acoustic training from checkpoint')
    parser.add_argument('--resume_vocoder', type=str, default=None,
                       help='Resume vocoder training from checkpoint')
    
    args = parser.parse_args()
    
    # Verify dataset exists
    data_path = Path(args.data_dir)
    if not data_path.exists():
        print(f"❌ Error: Dataset path does not exist: {args.data_dir}")
        return
    
    if not (data_path / "metadata.csv").exists():
        print(f"❌ Error: metadata.csv not found in {args.data_dir}")
        print(f"   This doesn't look like a valid LJSpeech-1.1 directory")
        return
    
    if not (data_path / "wavs").exists():
        print(f"❌ Error: 'wavs' directory not found in {args.data_dir}")
        return
    
    print(f"✓ Dataset verified: {data_path}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}")
    
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Initialize tokenizer (shared between models)
    print("\n📦 Initializing tokenizer...")
    tokenizer = PhonemeTokenizer()
    print(f"✓ Tokenizer ready (vocab size: {tokenizer.vocab_size})")
    
    # Train acoustic model
    if args.mode in ['acoustic', 'both']:
        print("\n" + "="*70)
        print("TRAINING ACOUSTIC MODEL (TACOTRON 2)")
        print("="*70)
        
        print("\n📊 Loading dataset for acoustic training...")
        acoustic_dataloader = get_ljspeech_dataloader(
            root_dir=args.data_dir,
            tokenizer=tokenizer,
            batch_size=args.acoustic_batch_size,
            num_workers=args.num_workers,
            shuffle=True
        )
        
        print(f"✓ Dataloader ready ({len(acoustic_dataloader)} batches per epoch)")
        
        print("\n🧠 Initializing acoustic model...")
        acoustic_model = AcousticModel(
            device=device,
            checkpoint_path=args.resume_acoustic
        )
        
        print("\n🚀 Starting acoustic training...")
        acoustic_trainer = AcousticTrainer(
            model=acoustic_model,
            dataloader=acoustic_dataloader,
            device=device,
            output_dir=Path(args.output_dir) / "acoustic",
            lr=args.acoustic_lr
        )
        
        try:
            acoustic_trainer.train(
                num_epochs=args.epochs,
                save_every=args.save_every
            )
            print("\n✅ Acoustic training completed successfully!")
            acoustic_checkpoint = Path(args.output_dir) / "acoustic" / "final_model.pt"
            print(f"   Final checkpoint: {acoustic_checkpoint}")
        except KeyboardInterrupt:
            print("\n⚠️  Training interrupted by user")
            print("   Checkpoint saved before interruption")
            return
        except Exception as e:
            print(f"\n❌ Error during acoustic training: {e}")
            import traceback
            traceback.print_exc()
            return
    
    # Train vocoder
    if args.mode in ['vocoder', 'both']:
        print("\n" + "="*70)
        print("TRAINING VOCODER (WAVEGLW)")
        print("="*70)
        
        print("\n📊 Loading dataset for vocoder training...")
        vocoder_dataloader = get_ljspeech_dataloader(
            root_dir=args.data_dir,
            tokenizer=tokenizer,
            batch_size=args.vocoder_batch_size,
            num_workers=args.num_workers,
            shuffle=True
        )
        
        print(f"✓ Dataloader ready ({len(vocoder_dataloader)} batches per epoch)")
        
        print("\n🧠 Initializing vocoder model...")
        vocoder_model = Vocoder(
            device=device,
            checkpoint_path=args.resume_vocoder
        )
        
        print("\n🚀 Starting vocoder training...")
        vocoder_trainer = VocoderTrainer(
            model=vocoder_model,
            dataloader=vocoder_dataloader,
            device=device,
            output_dir=Path(args.output_dir) / "vocoder",
            lr=args.vocoder_lr
        )
        
        try:
            vocoder_trainer.train(
                num_epochs=args.epochs,
                save_every=args.save_every
            )
            print("\n✅ Vocoder training completed successfully!")
            vocoder_checkpoint = Path(args.output_dir) / "vocoder" / "final_model.pt"
            print(f"   Final checkpoint: {vocoder_checkpoint}")
        except KeyboardInterrupt:
            print("\n⚠️  Training interrupted by user")
            print("   Checkpoint saved before interruption")
            return
        except Exception as e:
            print(f"\n❌ Error during vocoder training: {e}")
            import traceback
            traceback.print_exc()
            return
    
    # Summary
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    
    output_path = Path(args.output_dir)
    
    if args.mode in ['acoustic', 'both']:
        acoustic_path = output_path / "acoustic"
        if acoustic_path.exists():
            print(f"✓ Acoustic model checkpoints: {acoustic_path}")
    
    if args.mode in ['vocoder', 'both']:
        vocoder_path = output_path / "vocoder"
        if vocoder_path.exists():
            print(f"✓ Vocoder checkpoints: {vocoder_path}")
    
    print("\n📊 To monitor training with TensorBoard:")
    
    if args.mode in ['acoustic', 'both']:
        print(f"   tensorboard --logdir {output_path / 'acoustic' / 'logs'}")
    
    if args.mode in ['vocoder', 'both']:
        print(f"   tensorboard --logdir {output_path / 'vocoder' / 'logs'}")
    
    print("\n✅ Training complete! Models ready for inference.")


if __name__ == "__main__":
    main()
