"""
Acoustic Model.
Converts phoneme sequences into Mel Spectrograms.
Simplified FastSpeech-style architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, n_layers=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        # Simplified Transformer blocks
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x):
        # x: [B, T_text]
        embedded = self.embedding(x)
        return self.transformer(embedded)

class Decoder(nn.Module):
    def __init__(self, mel_channels=80, d_model=256, n_heads=4, n_layers=4):
        super().__init__()
        decoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=n_layers)
        self.mel_proj = nn.Linear(d_model, mel_channels)

    def forward(self, x):
        # x: [B, T_mel, d_model]
        decoded = self.transformer(x)
        return self.mel_proj(decoded)

class SimpleAcousticModel(nn.Module):
    """
    Minimal Acoustic Model.
    Inference: predictable duration.
    """
    def __init__(self, vocab_size, mel_channels=80, d_model=256):
        super().__init__()
        self.encoder = Encoder(vocab_size, d_model)
        self.decoder = Decoder(mel_channels, d_model)
        # Duration factor for inference: 
        # In a real model, this is predicted. For minimal demo, we can use a constant.
        self.mean_phoneme_duration = 5 # frames per phoneme (at ~22.5kHz, 256 shift -> ~80Hz)

    def forward(self, x):
        """
        x: [B, T_text] phonemes
        Returns: [B, T_mel, 80]
        """
        enc_out = self.encoder(x) # [B, T_text, d_model]
        
        # Length Regulator (Simplified for inference)
        # Repeat each phoneme embedding fixed number of times
        # [B, T_text, d_model] -> [B, T_text * dur, d_model]
        B, T, D = enc_out.shape
        upsampled = enc_out.unsqueeze(2).expand(-1, -1, self.mean_phoneme_duration, -1)
        upsampled = upsampled.reshape(B, T * self.mean_phoneme_duration, D)
        
        mel_out = self.decoder(upsampled)
        return mel_out

if __name__ == "__main__":
    model = SimpleAcousticModel(vocab_size=100)
    test_input = torch.randint(0, 100, (1, 15))
    mel = model(test_input)
    print(f"Input shape: {test_input.shape}")
    print(f"Mel Spectrogram shape: {mel.shape}") # Expect [1, 75, 80]
