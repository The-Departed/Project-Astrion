"""
Audio Utilities.
Functions for saving audio and DSP operations.
"""

import numpy as np
import scipy.io.wavfile as wav
import torch

def save_wav(audio: np.ndarray, path: str, sample_rate: int = 22050):
    """
    Saves a float32 numpy array as a 16-bit PCM WAV file.
    """
    # Normalize if needed
    if np.max(np.abs(audio)) > 1.0:
        audio = audio / np.max(np.abs(audio))
        
    # Convert to 16-bit PCM
    audio_int16 = (audio * 32767).astype(np.int16)
    wav.write(path, sample_rate, audio_int16)
    print(f"✓ Audio saved to {path}")

def denormalize_mel(mel: torch.Tensor) -> torch.Tensor:
    """Placeholder for mel denormalization logic."""
    return mel

# In a real system, you'd have more DSP helpers here (STFT, etc.)
