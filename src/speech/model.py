"""
Master TTS Model Wrapper.
Integrates G2P, Tokenizer, Acoustic Model, and Vocoder into a single pipeline.
"""
import torch
import torch.nn as nn
from .g2p import text_to_phonemes
from .tokenizer import PhonemeTokenizer
from .acoustic import AcousticModel
from .vocoder import Vocoder
from .utils import save_wav

class TTSModel(nn.Module):
    def __init__(self, model_path: str = None):
        super().__init__()
        self.tokenizer = PhonemeTokenizer()
        self.acoustic = AcousticModel(vocab_size=self.tokenizer.vocab_size)
        self.vocoder = Vocoder()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
        self.eval()

        if model_path:
            # Placeholder for loading weights if available
            try:
                self.load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"Loaded pretrained weights from {model_path}")
            except Exception as e:
                print(f"Failed to load weights: {e}. Running in random initialization mode.")

    def synthesize(self, text: str, output_path="output.wav"):
        """
        Full TTS pipeline execution.
        """
        print(f"Synthesizing: \"{text}\"")
        
        # 1. Text -> Phonemes
        phonemes = text_to_phonemes(text)
        
        # 2. Phonemes -> Tokens
        tokens = self.tokenizer.encode(phonemes).unsqueeze(0).to(self.device) # [1, T]
        
        # 3. Tokens -> Mel
        with torch.no_grad():
            mel = self.acoustic(tokens) # [1, T_mel, 80]
            
            # 4. Mel -> Audio
            audio = self.vocoder.mel_to_audio(mel)
            
        # 5. Save WAV
        save_wav(audio, output_path)
        return output_path
