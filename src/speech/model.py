"""
Master TTS Model Wrapper using pretrained components.
"""
import torch
import torch.nn as nn
from .g2p import text_to_phonemes
from .tokenizer import PhonemeTokenizer
from .acoustic import AcousticModel
from .vocoder import Vocoder
from .utils import save_wav

class TTSModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. Load Acoustic Model
        self.acoustic = AcousticModel(device=self.device)
        
        # 2. Load Tokenizer (using acoustic model's config for compatibility)
        self.tokenizer = PhonemeTokenizer(config=self.acoustic.config)
        
        # 3. Load Vocoder
        self.vocoder = Vocoder(device=self.device)
        
        self.to(self.device)
        self.eval()

    def synthesize(self, text: str, output_path="output.wav"):
        """
        Full TTS pipeline execution using pretrained models.
        """
        print(f"Synthesizing: \"{text}\"")
        
        # 1. Text -> Phonemes (G2P)
        # We use the existing G2P to keep the modular structure
        phonemes = text_to_phonemes(text)
        
        # 2. Phonemes -> Tokens
        # We need to make sure the tokens match the model's expectations.
        # Coqui models usually deal with phoneme strings.
        # We'll use the tokenizer to get IDs.
        tokens = self.tokenizer.encode(phonemes).unsqueeze(0).to(self.device)
        
        # 3. Tokens -> Mel (Acoustic)
        with torch.no_grad():
            mel = self.acoustic(tokens) # [1, T_mel, 80]
            
            # 4. Mel -> Audio (Vocoder)
            audio = self.vocoder.mel_to_audio(mel)
            
        # 5. Save WAV
        save_wav(audio, output_path)
        print(f"Speaking... (Saved to {output_path})")
        return output_path
