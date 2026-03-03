"""Test inference - generate mel spectrograms from text."""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Import the model from simple_train.py
sys.path.insert(0, str(Path(__file__).parent))
from simple_train import SimpleTTS

def test_inference():
    """Test if model can generate mel spectrograms from text."""
    
    print("=" * 70)
    print("TESTING MEL SPECTROGRAM GENERATION")
    print("=" * 70)
    
    # Load model
    print("\n📦 Loading trained model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SimpleTTS(vocab_size=256, hidden_dim=128, num_mel_bins=80)
    model = model.to(device)
    
    model_path = Path("outputs/simple_tts/model.pt")
    if not model_path.exists():
        print(f"❌ Model not found at {model_path}")
        return False
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"✓ Model loaded from {model_path}")
    
    # Test texts
    test_texts = [
        "The quick brown fox jumps over the lazy dog",
        "Hello world",
        "Neural text to speech synthesis"
    ]
    
    print(f"\n🧠 Device: {device}")
    print(f"\n📝 Testing with {len(test_texts)} sample texts...\n")
    
    output_dir = Path("outputs/inference")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        for idx, text in enumerate(test_texts):
            print(f"  Test {idx + 1}: '{text}'")
            
            # Convert text to token IDs
            text_ids = np.array([ord(c) for c in text[:100]], dtype=np.int64)
            text_ids = torch.from_numpy(text_ids).unsqueeze(0).to(device)  # [1, seq_len]
            
            # Get audio length (dummy - use fixed length)
            audio_lengths = torch.tensor([22050 * 2], dtype=torch.long).to(device)  # 2 seconds
            
            # Generate mel spectrogram
            mel_output = model(text_ids, audio_lengths)
            
            # Detach and move to CPU
            mel_np = mel_output[0].cpu().numpy()  # [time, 80]
            
            print(f"    ✓ Generated mel spectrogram shape: {mel_np.shape}")
            print(f"    ✓ Mel range: [{mel_np.min():.4f}, {mel_np.max():.4f}]")
            
            # Save mel spectrogram as image
            mel_image_path = output_dir / f"mel_{idx + 1}.png"
            plt.figure(figsize=(12, 4))
            plt.imshow(mel_np.T, aspect='auto', origin='lower', cmap='viridis')
            plt.colorbar(label='Magnitude (dB)')
            plt.title(f"Mel Spectrogram: {text}")
            plt.xlabel("Time")
            plt.ylabel("Mel Frequency Bin")
            plt.tight_layout()
            plt.savefig(mel_image_path, dpi=100)
            plt.close()
            print(f"    ✓ Saved mel spectrogram image to {mel_image_path}")
            
            # Save mel spec as numpy array
            mel_npy_path = output_dir / f"mel_{idx + 1}.npy"
            np.save(mel_npy_path, mel_np)
            print(f"    ✓ Saved mel spectrogram data to {mel_npy_path}")
    
    print("\n" + "=" * 70)
    print("✓ MEL SPECTROGRAM GENERATION TEST PASSED")
    print("=" * 70)
    print(f"\n📁 Output saved to: {output_dir}")
    print("\nYou can now add the vocoder to convert mel spectrograms to audio!")
    return True

if __name__ == "__main__":
    success = test_inference()
    sys.exit(0 if success else 1)
