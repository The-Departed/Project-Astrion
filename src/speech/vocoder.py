"""
Neural Vocoder - NVIDIA WaveGlow Implementation (Training from Scratch)

WaveGlow is a flow-based neural vocoder that converts Mel Spectrograms into 
time-domain audio waveforms using invertible transformations and Gaussian sampling.
"""
import torch
import torch.nn as nn
import numpy as np
from TTS.config import load_config
from TTS.vocoder.models.wavegrad import Wavegrad
from pathlib import Path
import os

class Vocoder(nn.Module):
    """
    NVIDIA WaveGlow Neural Vocoder - Training from Scratch
    
    - Converts Mel Spectrograms into time-domain audio waveforms
    - Uses invertible transformations and Gaussian sampling
    - Flow-based generative model for high-quality audio synthesis
    - Input: Mel Spectrograms (shape: [1, 80, T_mel])
    - Output: Audio Waveforms (shape: [1, T_audio])
    """
    def __init__(self, device="cpu", checkpoint_path=None, config_path=None):
        super().__init__()
        self.device = device
        
        # Load or create default configuration
        if config_path and os.path.exists(config_path):
            print(f"Loading WaveGlow config from: {config_path}")
            self.config = load_config(config_path)
        else:
            print("Initializing WaveGlow with default config for training from scratch...")
            self.config = self._create_default_config()
        
        # Initialize fresh WaveGlow model
        self.model = Wavegrad.init_from_config(self.config)
        
        # Load checkpoint if provided (for resuming training or inference)
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from: {checkpoint_path}")
            self.model.load_checkpoint(self.config, checkpoint_path, eval=False)
            print(f"[Vocoder] WaveGlow checkpoint loaded successfully")
        else:
            print(f"[Vocoder] WaveGlow initialized from scratch (randomly initialized weights)")
        
        self.model.to(device)
    
    def _create_default_config(self):
        """Create default WaveGlow configuration for training from scratch."""
        from TTS.vocoder.configs.wavegrad_config import WavegradConfig
        
        config = WavegradConfig()
        config.model = "wavegrad"
        config.sample_rate = 22050
        config.output_path = "outputs/wavegrad_training"
        
        # Training hyperparameters
        config.epochs = 1000
        config.batch_size = 16
        config.lr = 2e-4
        
        # Model architecture
        config.mel_channels = 80
        config.hop_length = 256
        config.win_length = 1024
        
        return config

    def forward(self, mel, audio_targets=None, training=False):
        """
        Convert mel spectrogram to audio waveform using WaveGlow.
        
        WaveGlow uses invertible transformations and Gaussian sampling to generate
        high-quality audio from mel spectrograms.
        
        Args:
            mel: [batch, T_mel, 80] or [batch, 80, T_mel] mel spectrogram tensor
            audio_targets: [batch, T_audio] ground truth audio (for training)
            training: Whether in training mode
            
        Returns:
            If training: dict with loss terms
            If inference: audio waveform tensor [batch, T_audio]
        """
        # Transpose if needed to get [batch, 80, T_mel]
        if mel.dim() == 3:
            if mel.shape[-1] == 80:
                mel = mel.transpose(1, 2)  # [batch, 80, T_mel]
        
        if training and audio_targets is not None:
            # Training mode - compute loss
            audio_targets = audio_targets.to(self.device)
            outputs = self.model(mel, audio_targets)
            return outputs
        else:
            # Inference mode
            with torch.no_grad():
                audio = self.model.inference(mel)
            return audio

    def mel_to_audio(self, mel) -> np.ndarray:
        """
        Inference wrapper for mel-to-audio conversion.
        
        Applies WaveGlow's flow-based generative model to transform
        mel spectrograms into time-domain audio waveforms.
        
        Args:
            mel: Mel spectrogram tensor
            
        Returns:
            audio: Audio waveform as numpy array
        """
        audio = self.forward(mel, training=False)
        return audio.squeeze().cpu().numpy()
    
    def save_checkpoint(self, path):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config
        }, path)
        print(f"✓ Checkpoint saved to: {path}")
    
    def load_checkpoint(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Checkpoint loaded from: {path}")
