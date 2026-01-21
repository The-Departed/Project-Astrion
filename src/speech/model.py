"""
TTS Model Wrapper.
Combines G2P, Tokenizer, Acoustic Model, and Vocoder.
"""

import torch
import torch.nn as nn
from .g2p import text_to_phonemes
from .tokenizer import PhonemeTokenizer
from .acoustic import SimpleAcousticModel
from .vocoder import SimpleVocoder

class NeuralTTS(nn.Module):
    """
    End-to-end Neural TTS system.
    """
    def __init__(self):
        super().__init__()
        self.tokenizer = PhonemeTokenizer()
        self.acoustic = SimpleAcousticModel(vocab_size=self.tokenizer.vocab_size)
        self.vocoder = SimpleVocoder()
        
    def forward(self, text: str):
        """
        Generic forward for training/inference. 
        In strict inference mode, use predict().
        """
        phonemes = text_to_phonemes(text)
        ids = torch.LongTensor(self.tokenizer.encode(phonemes)).unsqueeze(0)
        
        mel = self.acoustic(ids)
        audio = self.vocoder(mel)
        return audio

    @torch.no_grad()
    def generate(self, text: str):
        """
        Inference routine.
        """
        self.eval()
        phonemes = text_to_phonemes(text)
        device = next(self.parameters()).device
        ids = torch.LongTensor(self.tokenizer.encode(phonemes)).unsqueeze(0).to(device)
        
        # 1. Text -> Mel
        mel = self.acoustic(ids)
        
        # 2. Mel -> Waveform
        audio = self.vocoder(mel)
        
        return audio.squeeze(0).cpu().numpy()
