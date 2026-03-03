"""
Acoustic Model wrapping pretrained NVIDIA Tacotron 2.
Uses attention-based sequence-to-sequence modeling to convert text/phonemes to Mel Spectrograms.
"""
import torch
import torch.nn as nn
import numpy as np
from TTS.utils.manage import ModelManager
from TTS.config import load_config
from TTS.tts.models.tacotron2 import Tacotron2

class AcousticModel(nn.Module):
    """
    NVIDIA Tacotron 2 Acoustic Model:
    - Predicts Mel Spectrograms autogressively using attention-based sequence-to-sequence modeling
    - Input: Phoneme sequences
    - Output: Mel Spectrograms (shape: [1, T_mel, 80])
    """
    
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        
        # Use NVIDIA Tacotron 2 model trained on LJSpeech dataset
        model_name = "tts_models/en/ljspeech/tacotron2"
        
        print(f"Loading pretrained acoustic model (NVIDIA Tacotron 2): {model_name}...")
        manager = ModelManager()
        model_path, config_path, _ = manager.download_model(model_name)
        
        self.config = load_config(config_path)
        self.model = Tacotron2.init_from_config(self.config)
        self.model.load_checkpoint(self.config, model_path, eval=True)
        self.model.to(device)
        self.model.eval()
        
        # Mel spectrogram properties
        self.mel_dim = 80  # Standard mel spectrogram dimension
        print(f"[AcousticModel] Tacotron 2 loaded successfully")

    def forward(self, phoneme_ids):
        """
        Convert phoneme IDs to Mel Spectrogram using Tacotron 2.
        
        Args:
            phoneme_ids: [batch, T_text] tensor of phoneme IDs
            
        Returns:
            mel: [batch, T_mel, 80] mel spectrogram tensor
        """
        # Ensure input is on the correct device
        phoneme_ids = phoneme_ids.to(self.device)
        
        # Calculate lengths for proper attention masking in Tacotron 2
        lengths = torch.LongTensor([phoneme_ids.shape[1]]).to(self.device)
        
        with torch.no_grad():
            # Tacotron 2 inference returns dict with 'model_outputs' key
            outputs = self.model.inference(
                phoneme_ids, 
                aux_input={'x_lengths': lengths}
            )
            mel = outputs['model_outputs']
        
        return mel
    
    def get_mel_channels(self):
        """Returns the number of mel spectrogram channels (80)."""
        return self.mel_dim
