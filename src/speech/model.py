"""
Master TTS Model Wrapper - Robust Neural Implementation
"""
import os
import torch
import torch.nn as nn

class TTSModel:
    """
    Robust wrapper for Coqui TTS using FastPitch + HiFi-GAN (LJSpeech).
    Bypasses broken manual checkpoint/random-init pipelines.
    """
    def __init__(self, **kwargs):
        print("\n" + "="*60)
        print("Initializing Robust Neural TTS Pipeline (Coqui FastPitch)")
        print("="*60)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Force CPU if we hit the Streamlit/CUDA conflict earlier
        if os.environ.get("USE_TORCH") == "1":
            self.device = "cpu"
            
        print(f"[TTS] Loading pretrained FastPitch models onto {self.device}...")
        try:
            from TTS.api import TTS
            # We use FastPitch for extremely robust, high-quality, real-time single-speaker neural speech
            self.tts = TTS(model_name="tts_models/en/ljspeech/fast_pitch").to(self.device)
            print("[TTS] Engine Loaded Successfully!")
        except Exception as e:
            print(f"[TTS] Main engine fail. Falling back to pyttsx3. Error: {e}")
            self.tts = None
            import pyttsx3
            self.engine = pyttsx3.init()
            
    def synthesize(self, text: str, output_path="output.wav") -> str:
        """Synthesizes text to output path."""
        print(f"\n[Synthesis] Generating: \"{text}\"")
        if self.tts:
            self.tts.tts_to_file(text=text, file_path=output_path)
        else:
            self.engine.save_to_file(text, output_path)
            self.engine.runAndWait()
            
        print(f"✓ Audio saved to: {output_path}")
        return output_path
