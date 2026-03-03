"""Simple Neural Vocoder - converts mel spectrograms to audio waveforms."""

import torch
import torch.nn as nn

class SimpleVocoder(nn.Module):
    """Simple neural vocoder for mel-to-audio conversion."""
    
    def __init__(self, num_mel_bins=80, hidden_dim=128):
        super().__init__()
        self.num_mel_bins = num_mel_bins
        self.hidden_dim = hidden_dim
        
        # Mel spectrogram encoder
        self.mel_encoder = nn.Sequential(
            nn.Linear(num_mel_bins, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Decoder (RNN) to reconstruct waveform
        self.decoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=False
        )
        
        # Output layers to generate audio samples
        self.out_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh()  # Output in [-1, 1]
        )
    
    def forward(self, mel_spectrogram):
        """
        Convert mel spectrogram to waveform.
        
        Args:
            mel_spectrogram: [batch, time, num_mel_bins]
        
        Returns:
            waveform: [batch, time, 1]
        """
        # Encode mel spectrogram
        mel_encoded = self.mel_encoder(mel_spectrogram)  # [batch, time, hidden_dim]
        
        # Decode through RNN
        decoded, _ = self.decoder(mel_encoded)  # [batch, time, hidden_dim]
        
        # Generate audio samples
        audio = self.out_layers(decoded)  # [batch, time, 1]
        
        return audio.squeeze(-1)  # [batch, time]

# Alternative: Simple upsampling vocoder
class UpsamplingVocoder(nn.Module):
    """Simpler upsampling-based vocoder."""
    
    def __init__(self, num_mel_bins=80, hidden_dim=128):
        super().__init__()
        self.num_mel_bins = num_mel_bins
        
        # Transposed conv layers to upsample and convert to audio
        self.layers = nn.Sequential(
            nn.ConvTranspose1d(num_mel_bins, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(hidden_dim, hidden_dim // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(hidden_dim // 2, 1, kernel_size=4, stride=1, padding=1),
            nn.Tanh()
        )
    
    def forward(self, mel_spectrogram):
        """
        Convert mel spectrogram to waveform.
        
        Args:
            mel_spectrogram: [batch, time, num_mel_bins]
        
        Returns:
            waveform: [batch, time * upsample_factor]
        """
        # Expected shape for conv: [batch, channels, time]
        mel = mel_spectrogram.transpose(1, 2)  # [batch, num_mel_bins, time]
        
        # Process through conv layers
        audio = self.layers(mel)  # [batch, 1, time * upsampling]
        
        return audio.squeeze(1)  # [batch, time]
