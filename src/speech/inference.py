"""
Inference script for testing the TTS system.
"""
import sys
import torch
from .model import TTSModel

def run_tts(text: str, output: str = "output.wav"):
    model = TTSModel()
    model.synthesize(text, output)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        text = "This is a neural speech synthesis test."
    run_tts(text)
