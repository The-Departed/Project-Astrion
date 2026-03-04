"""
Audio utilities for saving and processing waveforms.
"""
import numpy as np
import scipy.io.wavfile as wav

def save_wav(audio: np.ndarray, path: str, sample_rate: int = 22050):
    """
    Saves a float32 audio array to a 16-bit PCM WAV file.
    """
    # Normalize if needed
    if np.max(np.abs(audio)) > 1.0:
        audio = audio / (np.max(np.abs(audio)) + 1e-6)
    
    # Convert to 16-bit PCM
    audio_int16 = (audio * 32767).astype(np.int16)
    wav.write(path, sample_rate, audio_int16)
    print(f"✓ Saved audio to: {path}")
