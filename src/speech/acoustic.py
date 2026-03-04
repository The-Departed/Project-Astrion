"""
Acoustic Model - NVIDIA Tacotron 2 Implementation (Training from Scratch)

Tacotron 2 predicts Mel Spectrograms autoregressively using attention-based 
sequence-to-sequence modeling.

Key Features:
- Attention-based sequence-to-sequence architecture
- Autoregressive mel spectrogram prediction
- Converts text/phonemes to 80-dimensional mel spectrograms
- Trained from scratch on LJSpeech dataset (22.5 kHz, ~24 hours)
"""
import torch
import torch.nn as nn
import numpy as np
from TTS.config import load_config
from TTS.tts.models.tacotron2 import Tacotron2
from pathlib import Path
import os

class AcousticModel(nn.Module):
    """
    NVIDIA Tacotron 2 Acoustic Model - Training from Scratch
    
    Tacotron 2 predicts Mel Spectrograms autoregressively using attention-based 
    sequence-to-sequence modeling.
    
    Architecture:
    - Encoder: Extracts linguistic features from phoneme sequences
    - Attention Mechanism: Aligns input phonemes to output mel frames
    - Decoder: Autoregressively generates mel spectrogram frames
    
    Input: Phoneme sequences (tokenized)
    Output: Mel Spectrograms (shape: [batch, T_mel, 80])
    
    Training Data: LJSpeech dataset (22.5 kHz, single speaker, ~24 hours)
    """
    
    def __init__(self, device="cpu", checkpoint_path=None, config_path=None):
        super().__init__()
        self.device = device
        
        # Load or create default configuration
        if config_path and os.path.exists(config_path):
            print(f"Loading Tacotron 2 config from: {config_path}")
            self.config = load_config(config_path)
        else:
            print("Initializing Tacotron 2 with default config for training from scratch...")
            self.config = self._create_default_config()
        
        # Initialize fresh Tacotron 2 model
        self.model = Tacotron2.init_from_config(self.config)
        
        # Load checkpoint if provided (for resuming training or inference)
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from: {checkpoint_path}")
            self.model.load_checkpoint(self.config, checkpoint_path, eval=False)
            print(f"[AcousticModel] Tacotron 2 checkpoint loaded successfully")
        else:
            print(f"[AcousticModel] Tacotron 2 initialized from scratch (randomly initialized weights)")
        
        self.model.to(device)
        
        # Mel spectrogram properties
        self.mel_dim = 80  # Standard mel spectrogram dimension
    
    def _create_default_config(self):
        """Create default Tacotron 2 configuration for training from scratch."""
        from TTS.tts.configs.tacotron2_config import Tacotron2Config
        
        config = Tacotron2Config()
        config.num_chars = 148  # Phoneme vocabulary size
        config.num_mels = 80
        config.model = "tacotron2"
        config.sample_rate = 22050
        config.output_path = "outputs/tacotron2_training"
        
        # Training hyperparameters
        config.epochs = 1000
        config.batch_size = 32
        config.lr = 1e-3
        config.warmup_steps = 4000
        
        # Model architecture
        config.encoder_embedding_dim = 512
        config.attention_dim = 128
        config.decoder_output_dim = 80
        config.postnet_embedding_dim = 512
        
        return config

    def forward(self, phoneme_ids, mel_targets=None, training=False):
        """
        Convert phoneme IDs to Mel Spectrogram using Tacotron 2.
        
        Args:
            phoneme_ids: [batch, T_text] tensor of phoneme IDs
            mel_targets: [batch, T_mel, 80] ground truth mel spectrograms (for training)
            training: Whether in training mode
            
        Returns:
            If training: dict with 'model_outputs', 'mel_outputs', 'alignments', etc.
            If inference: mel spectrogram tensor [batch, T_mel, 80]
        """
        # Ensure input is on the correct device
        phoneme_ids = phoneme_ids.to(self.device)
        
        if training and mel_targets is not None:
            # Training mode - forward pass with teacher forcing
            mel_targets = mel_targets.to(self.device)
            
            # Transpose mel_targets from [batch, time, mel] to [batch, mel, time] for Tacotron 2
            if mel_targets.dim() == 3:
                mel_targets = mel_targets.transpose(1, 2)  # [batch, 80, time]
            
            # Get lengths for masking
            text_lengths = torch.LongTensor([phoneme_ids.shape[1]] * phoneme_ids.shape[0]).to(self.device)
            mel_lengths = torch.LongTensor([mel_targets.shape[2]] * mel_targets.shape[0]).to(self.device)
            
            # Forward pass with auxiliary input
            outputs = self.model(
                phoneme_ids, 
                mel_targets,
                aux_input={'x_lengths': text_lengths, 'y_lengths': mel_lengths}
            )
            return outputs
        else:
            # Inference mode
            text_lengths = torch.LongTensor([phoneme_ids.shape[1]] * phoneme_ids.shape[0]).to(self.device)
            
            with torch.no_grad():
                # Tacotron 2 inference
                outputs = self.model.inference(
                    phoneme_ids, 
                    aux_input={'x_lengths': text_lengths}
                )
                mel = outputs['model_outputs']
            
            return mel
    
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
    
    def get_mel_channels(self):
        """Returns the number of mel spectrogram channels (80)."""
        return self.mel_dim
