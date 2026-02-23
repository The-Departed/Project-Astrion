"""
Neural Vocoder wrapping pretrained HiFi-GAN.
"""
import torch
import torch.nn as nn
import numpy as np
from TTS.utils.manage import ModelManager
from TTS.config import load_config
from TTS.vocoder.models.gan import GAN

class Vocoder(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        vocoder_name = "vocoder_models/en/ljspeech/hifigan_v2"
        
        manager = ModelManager()
        print(f"Loading pretrained vocoder: {vocoder_name}...")
        model_path, config_path, _ = manager.download_model(vocoder_name)
        
        # Load HiFi-GAN config directly
        self.config = load_config(config_path)
        
        # Initialize and load model directly to avoid Synthesizer overhead/errors
        self.model = GAN.init_from_config(self.config)
        self.model.load_checkpoint(self.config, model_path, eval=True)
        self.model.to(device)
        self.model.eval()

    def forward(self, mel):
        """
        Input: [1, T_mel, 80] mel spectrogram
        Output: [1, T_audio] waveform
        """
        if mel.dim() == 3:
            if mel.shape[-1] == 80:
                mel = mel.transpose(1, 2)
        
        with torch.no_grad():
            audio = self.model.inference(mel)
        return audio

    def mel_to_audio(self, mel) -> np.ndarray:
        """
        Inference wrapper.
        """
        audio = self.forward(mel)
        return audio.squeeze().cpu().numpy()
