"""
TTS Inference Pipeline.
Main script to generate audio from text.
"""

import os
import sys
from pathlib import Path
import torch

# Ensure local imports work correctly
sys.path.append(str(Path(__file__).resolve().parent.parent))

from .model import NeuralTTS
from .utils import save_wav

class TTSInference:
    def __init__(self, model_path: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing TTS on {self.device}...")
        self.model = NeuralTTS().to(self.device)
        
        if model_path and os.path.exists(model_path):
            print(f"Loading weights from {model_path}...")
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            print("Warning: No pre-trained weights found. Using random initialization (results will be noise).")
            
        self.model.eval()

    def run(self, text: str, output_path: str = "output.wav"):
        """
        Runs the full pipeline.
        """
        print(f"Processing text: '{text}'")
        with torch.no_grad():
            audio = self.model.generate(text)
            save_wav(audio, output_path)
        return output_path

if __name__ == "__main__":
    tts = TTSInference()
    tts.run("This is a neural text to speech system.", "test_output.wav")
