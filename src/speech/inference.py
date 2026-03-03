"""
Inference script for testing the TTS system (Trained from Scratch).

Usage:
    python inference.py "Your text here"
    python inference.py "Your text here" output.wav
    
With trained checkpoints:
    python inference.py "Your text here" --acoustic_checkpoint path/to/acoustic.pt --vocoder_checkpoint path/to/vocoder.pt
    
Example:
    python inference.py "Hello world, this is a test."
    python inference.py "Neural text to speech synthesis." my_audio.wav
"""
import sys
import os
import torch

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import TTSModel

def run_tts(text: str, output: str = "output.wav"):
    """
    Run the TTS inference pipeline.
    
    Args:
        text: Input text to synthesize
        output: Output WAV file path
    """
    print(f"\n{'='*70}")
    print("NVIDIA Tacotron 2 TTS Inference")
    print(f"{'='*70}")
    
    try:
        model = TTSModel()
        model.synthesize(text, output)
        print(f"\n✓ Success! Audio saved to: {os.path.abspath(output)}")
    except Exception as e:
        print(f"\n✗ Error during synthesis: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    # Parse command line arguments
    if len(sys.argv) < 2:
        # Default test text if no arguments provided
        text = "This is a neural speech synthesis test using NVIDIA Tacotron 2 acoustic model."
        output = "output.wav"
    elif len(sys.argv) == 2:
        # Text provided, use default output filename
        text = sys.argv[1]
        output = "output.wav"
    else:
        # Both text and output provided
        text = " ".join(sys.argv[1:-1])
        output = sys.argv[-1]
    
    run_tts(text, output)
