"""
Neural Vocoder.
Converts Mel Spectrograms into raw audio waveforms.
Inspired by HiFi-GAN/MelGAN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)

    def forward(self, x):
        res = x
        x = F.leaky_relu(self.conv1(x), 0.1)
        x = self.conv2(x)
        return x + res

class SimpleVocoder(nn.Module):
    """
    Minimal Neural Vocoder.
    Upsamples Mel Spectrogram (80 bins) to Audio samples (~22.05kHz).
    Mel [B, 80, T_mel] -> Waveform [B, 1, T_mel * 256]
    """
    def __init__(self, mel_channels=80):
        super().__init__()
        # Upsampling layers: 256x total (4 * 4 * 4 * 4)
        self.upsample = nn.ModuleList([
            nn.ConvTranspose1d(mel_channels, 256, 16, stride=4, padding=6), # x4
            nn.ConvTranspose1d(256, 128, 16, stride=4, padding=6),        # x4
            nn.ConvTranspose1d(128, 64, 16, stride=4, padding=6),         # x4
            nn.ConvTranspose1d(64, 32, 16, stride=4, padding=6)           # x4
        ])
        
        self.res_blocks = nn.ModuleList([
            ResBlock(256),
            ResBlock(128),
            ResBlock(64),
            ResBlock(32)
        ])
        
        self.final_conv = nn.Conv1d(32, 1, 7, padding=3)

    def forward(self, x):
        """
        x: [B, T_mel, 80]
        """
        # [B, T_mel, 80] -> [B, 80, T_mel]
        x = x.transpose(1, 2)
        
        for up, res in zip(self.upsample, self.res_blocks):
            x = F.leaky_relu(up(x), 0.1)
            x = res(x)
            
        x = torch.tanh(self.final_conv(x))
        return x.squeeze(1) # [B, T_audio]

if __name__ == "__main__":
    vocoder = SimpleVocoder()
    test_mel = torch.randn(1, 50, 80)
    audio = vocoder(test_mel)
    print(f"Mel shape: {test_mel.shape}")
    print(f"Audio shape: {audio.shape}") # Expect 50 * 256 = 12800 samples
