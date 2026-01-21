"""
Neural Vocoder: Converts Mel Spectrograms to Audio Waveforms.
Simplified GAN-based upsampling architecture.
"""
import torch
import torch.nn as nn
import numpy as np

class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv = nn.ConvTranspose1d(
            in_channels, out_channels, 
            kernel_size=stride*2, stride=stride, padding=stride//2
        )
        self.res = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(out_channels, out_channels, 3, padding=1)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x + self.res(x)
        return x

class Vocoder(nn.Module):
    """
    Mel [B, T_mel, 80] -> Waveform [B, T_audio]
    Upsampling factor: 256x (16 * 16 or 8 * 8 * 4 etc)
    Target Sample Rate: 22050 Hz
    """
    def __init__(self, mel_channels=80):
        super().__init__()
        # Total upsampling = 8 * 8 * 2 * 2 = 256
        self.upsamples = nn.Sequential(
            UpsampleBlock(mel_channels, 128, stride=8),
            UpsampleBlock(128, 64, stride=8),
            UpsampleBlock(64, 32, stride=2),
            UpsampleBlock(32, 16, stride=2)
        )
        self.final_conv = nn.Conv1d(16, 1, 7, padding=3)

    def forward(self, mel):
        # mel: [B, T_mel, 80]
        x = mel.transpose(1, 2) # [B, 80, T_mel]
        x = self.upsamples(x)
        x = torch.tanh(self.final_conv(x))
        return x.squeeze(1) # [B, T_audio]

    def mel_to_audio(self, mel) -> np.ndarray:
        """
        Inference wrapper.
        mel: torch.Tensor [1, T, 80]
        Returns: numpy.ndarray
        """
        self.eval()
        with torch.no_grad():
            audio = self.forward(mel)
        return audio.squeeze(0).cpu().numpy()

if __name__ == "__main__":
    vocoder = Vocoder()
    dummy_mel = torch.randn(1, 50, 80)
    audio = vocoder.mel_to_audio(dummy_mel)
    print(f"Mel shape: {dummy_mel.shape}")
    print(f"Audio shape: {audio.shape}") # 50 * 256 = 12800 samples
