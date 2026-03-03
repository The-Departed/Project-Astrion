"""
Quick start guide for TTS training and inference.

This script provides an interactive quick-start guide to help users:
1. Validate their dataset
2. Train models
3. Generate speech

Run with:
    python quickstart_tts.py
"""

import sys
from pathlib import Path
import subprocess


def print_header(title):
    """Print formatted header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def print_section(title):
    """Print formatted section."""
    print(f"\n{title}")
    print("-" * 70)


def validate_installation():
    """Check if required packages are installed."""
    print_header("CHECKING INSTALLATION")
    
    required_packages = {
        'torch': "PyTorch",
        'torchaudio': "TorchAudio",
        'librosa': "Librosa",
        'coqui-tts': "Coqui TTS",
        'g2p_en': "G2P English"
    }
    
    missing = []
    
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {name}")
        except ImportError:
            print(f"❌ {name} - MISSING")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✅ All packages installed!")
    return True


def dataset_validation():
    """Guide user through dataset validation."""
    print_header("DATASET VALIDATION")
    
    print_section("Step 1: Prepare Dataset")
    print("""
1. Download LJSpeech dataset:
   wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
   tar -xvjf LJSpeech-1.1.tar.bz2

2. Check the directory structure:
   LJSpeech-1.1/
   ├── metadata.csv
   └── wavs/
       ├── LJ001-0001.wav
       └── ...
    """)
    
    dataset_dir = input("\nEnter path to LJSpeech-1.1 directory: ").strip()
    dataset_path = Path(dataset_dir)
    
    if not dataset_path.exists():
        print(f"❌ Directory not found: {dataset_dir}")
        return None
    
    if not (dataset_path / "metadata.csv").exists():
        print(f"❌ metadata.csv not found in {dataset_dir}")
        return None
    
    if not (dataset_path / "wavs").exists():
        print(f"❌ wavs directory not found in {dataset_dir}")
        return None
    
    print(f"✓ Dataset found at: {dataset_path}")
    
    # Validate with script
    print("\n🔍 Validating dataset...")
    cmd = [
        sys.executable, "-m", "src.speech.data_utils",
        "--dataset_dir", dataset_dir,
        "--validate",
        "--stats",
        "--output_stats", str(dataset_path / "stats.json")
    ]
    
    try:
        subprocess.run(cmd, check=True)
        return str(dataset_path)
    except subprocess.CalledProcessError:
        print("❌ Dataset validation failed")
        return None


def training_guide(dataset_dir):
    """Guide user through training."""
    print_header("MODEL TRAINING")
    
    print_section("Training Options")
    print("""
    1. Train Acoustic Model (Tacotron 2) only
    2. Train Vocoder (WaveGlow) only
    3. Train Both Models
    """)
    
    choice = input("Select option (1-3): ").strip()
    
    mode_map = {'1': 'acoustic', '2': 'vocoder', '3': 'both'}
    if choice not in mode_map:
        print("❌ Invalid choice")
        return
    
    mode = mode_map[choice]
    
    print_section("Training Parameters")
    print(f"   Dataset: {dataset_dir}")
    print(f"   Model: {mode.upper()}")
    
    # Get output directory
    output_dir = input("\nOutput directory (default: outputs/training): ").strip()
    if not output_dir:
        output_dir = "outputs/training"
    
    # Get epochs
    epochs = input("Number of epochs (default: 1000): ").strip()
    if not epochs:
        epochs = 1000
    else:
        epochs = int(epochs)
    
    # Get batch sizes
    batch_size = input("Batch size (default: 32): ").strip()
    if not batch_size:
        batch_size = 32
    else:
        batch_size = int(batch_size)
    
    # Confirm
    print_section("Starting Training")
    print(f"   Mode: {mode.upper()}")
    print(f"   Dataset: {dataset_dir}")
    print(f"   Output: {output_dir}")
    print(f"   Epochs: {epochs}")
    print(f"   Batch Size: {batch_size}")
    
    confirm = input("\nStart training? (y/n): ").strip().lower()
    if confirm != 'y':
        print("Cancelled.")
        return
    
    # Run training
    cmd = [
        sys.executable, "examples/train_tts_example.py",
        "--mode", mode,
        "--data_dir", dataset_dir,
        "--output_dir", output_dir,
        "--epochs", str(epochs),
        "--acoustic_batch_size", str(batch_size)
    ]
    
    print("\n🚀 Starting training...")
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted")
    except Exception as e:
        print(f"❌ Error: {e}")


def inference_guide():
    """Guide user through inference."""
    print_header("SPEECH SYNTHESIS (INFERENCE)")
    
    print_section("Setup")
    acoustic_ckpt = input("Path to acoustic model checkpoint: ").strip()
    vocoder_ckpt = input("Path to vocoder checkpoint: ").strip()
    
    acoustic_path = Path(acoustic_ckpt)
    vocoder_path = Path(vocoder_ckpt)
    
    if not acoustic_path.exists():
        print(f"❌ Acoustic checkpoint not found: {acoustic_ckpt}")
        return
    
    if not vocoder_path.exists():
        print(f"❌ Vocoder checkpoint not found: {vocoder_ckpt}")
        return
    
    print(f"✓ Checkpoints verified")
    
    print_section("Synthesis Options")
    print("""
    1. Interactive mode (enter text to synthesize)
    2. Synthesize single text
    3. Demo (generate sample outputs)
    """)
    
    choice = input("Select option (1-3): ").strip()
    
    if choice == '1':
        # Interactive
        cmd = [
            sys.executable, "examples/inference_tts_example.py",
            "--interactive",
            "--acoustic_checkpoint", acoustic_ckpt,
            "--vocoder_checkpoint", vocoder_ckpt
        ]
    elif choice == '2':
        # Single text
        text = input("Enter text to synthesize: ").strip()
        if not text:
            print("No text provided")
            return
        
        output = input("Output file (default: output.wav): ").strip()
        if not output:
            output = "output.wav"
        
        cmd = [
            sys.executable, "examples/inference_tts_example.py",
            text,
            "--acoustic_checkpoint", acoustic_ckpt,
            "--vocoder_checkpoint", vocoder_ckpt,
            "--output", output
        ]
    elif choice == '3':
        # Demo
        cmd = [
            sys.executable, "examples/inference_tts_example.py",
            "--acoustic_checkpoint", acoustic_ckpt,
            "--vocoder_checkpoint", vocoder_ckpt
        ]
    else:
        print("Invalid choice")
        return
    
    print("\n🎤 Starting synthesis...")
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n⚠️  Synthesis interrupted")
    except Exception as e:
        print(f"❌ Error: {e}")


def main():
    """Main function."""
    print("\n" + "="*70)
    print("  TTS TRAINING & INFERENCE QUICK START")
    print("="*70)
    
    print_section("Main Menu")
    print("""
    1. Check Installation
    2. Validate Dataset
    3. Train Models
    4. Generate Speech (Inference)
    5. Exit
    """)
    
    while True:
        choice = input("Select option (1-5): ").strip()
        
        if choice == '1':
            if validate_installation():
                input("\nPress Enter to continue...")
        
        elif choice == '2':
            dataset_dir = dataset_validation()
            if dataset_dir:
                input("\nPress Enter to continue...")
        
        elif choice == '3':
            dataset_dir = input("Enter path to dataset: ").strip()
            if Path(dataset_dir).exists():
                training_guide(dataset_dir)
            else:
                print("Dataset not found")
            input("\nPress Enter to continue...")
        
        elif choice == '4':
            inference_guide()
            input("\nPress Enter to continue...")
        
        elif choice == '5':
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice")
        
        print()


if __name__ == "__main__":
    main()
