"""
Master TTS Model Wrapper using pretrained components.

Two-Stage Neural Text-to-Speech Pipeline:
1. Text Frontend: NVIDIA English Cleaners - Normalize raw text
2. Acoustic Model: NVIDIA Tacotron 2 - Text/Phonemes → Mel Spectrograms  
3. Vocoder: HiFi-GAN - Mel Spectrograms → Audio Waveforms

Architecture:
    Text → [Text Frontend] → [G2P] → [Tacotron 2] → [HiFi-GAN] → Audio
"""
import torch
import torch.nn as nn
from .g2p import text_to_phonemes
from .tokenizer import PhonemeTokenizer
from .acoustic import AcousticModel
from .vocoder import Vocoder
from .text_frontend import normalize_text
from .utils import save_wav

class TTSModel(nn.Module):
    """
    Full Text-to-Speech system combining:
    - Text Frontend (NVIDIA English Cleaners) for text normalization
    - Acoustic Model (NVIDIA Tacotron 2) for phoneme-to-mel spectrogram
    - Vocoder (HiFi-GAN) for mel spectrogram-to-audio
    
    Dataset: LJSpeech (22.5 kHz, ~24 hours of clean studio-recorded speech)
    """
    
    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print("\n" + "="*60)
        print("Initializing Two-Stage Neural TTS Pipeline")
        print("="*60)
        
        # 1. Load Acoustic Model (NVIDIA Tacotron 2)
        print("\n[1/3] Loading Acoustic Model (NVIDIA Tacotron 2)...")
        self.acoustic = AcousticModel(device=self.device)
        
        # 2. Load Tokenizer (using acoustic model's config for compatibility)
        print("[2/3] Loading Tokenizer...")
        self.tokenizer = PhonemeTokenizer(config=self.acoustic.config)
        
        # 3. Load Vocoder (HiFi-GAN)
        print("[3/3] Loading Vocoder (HiFi-GAN)...")
        self.vocoder = Vocoder(device=self.device)
        
        self.to(self.device)
        self.eval()
        print("\n" + "="*60)
        print("TTS Pipeline Ready!")
        print("="*60 + "\n")

    def synthesize(self, text: str, output_path="output.wav") -> str:
        """
        Full TTS pipeline execution using pretrained models.
        
        Pipeline:
        1. Text Frontend: Normalize raw text (expand abbreviations, numbers, etc.)
        2. G2P: Convert text to phonemes
        3. Acoustic Model: Phonemes → Mel Spectrograms (Tacotron 2)
        4. Vocoder: Mel Spectrograms → Audio (HiFi-GAN)
        5. Save: Write audio to WAV file
        
        Args:
            text: Raw input text
            output_path: Output WAV file path
            
        Returns:
            Path to generated audio file
        """
        print(f"\n[Synthesis] Input text: \"{text}\"")
        
        # Step 1: Text Frontend - Normalize input text
        print(f"[1/5] Text Frontend (NVIDIA English Cleaners)...")
        normalized_text = normalize_text(text)
        print(f"      Normalized: \"{normalized_text}\"")
        
        # Step 2: Text → Phonemes (G2P)
        print(f"[2/5] Grapheme-to-Phoneme conversion...")
        phonemes = text_to_phonemes(normalized_text)
        print(f"      Phonemes: {phonemes[:20]}..." if len(phonemes) > 20 else f"      Phonemes: {phonemes}")
        
        # Step 3: Phonemes → Tokens
        print(f"[3/5] Phoneme tokenization...")
        tokens = self.tokenizer.encode(phonemes).unsqueeze(0).to(self.device)
        print(f"      Token shape: {tokens.shape}")
        
        # Step 4: Tokens → Mel Spectrograms (Acoustic Model - Tacotron 2)
        print(f"[4/5] Acoustic Model (NVIDIA Tacotron 2): Phonemes → Mel Spectrograms...")
        with torch.no_grad():
            mel = self.acoustic(tokens)  # [1, T_mel, 80]
            print(f"      Mel spectrogram shape: {mel.shape}")
            
            # Step 5: Mel → Audio (Vocoder)
            print(f"[5/5] Vocoder (HiFi-GAN): Mel Spectrograms → Audio...")
            audio = self.vocoder.mel_to_audio(mel)
            print(f"      Audio shape: {audio.shape}")
        
        # Step 6: Save WAV
        save_wav(audio, output_path)
        print(f"\n✓ Audio saved to: {output_path}")
        return output_path
