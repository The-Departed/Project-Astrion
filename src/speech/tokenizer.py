"""
Phoneme Tokenizer compatible with pretrained Coqui models.
"""
import torch
import re
from TTS.tts.utils.text.tokenizer import TTSTokenizer

class PhonemeTokenizer:
    def __init__(self, config=None):
        if config:
            tok = TTSTokenizer.init_from_config(config)
            if isinstance(tok, tuple):
                self.tokenizer = tok[0]
            else:
                self.tokenizer = tok
                
            # Internal symbol list cache
            self._symbols = []
            try:
                if hasattr(self.tokenizer, 'characters'):
                    chars = self.tokenizer.characters
                    if hasattr(chars, 'symbols'):
                        self._symbols = chars.symbols
                    else:
                        # Fallback for IPAPhonemes and others that are list-like
                        self._symbols = list(chars)
                elif hasattr(self.tokenizer, 'vocab'):
                    self._symbols = list(self.tokenizer.vocab.keys())
            except:
                 pass
            
            self.vocab_size = len(self._symbols) if self._symbols else 256
        else:
            self.tokenizer = None
            self.vocab_size = 0
            self._symbols = []

    def encode(self, phonemes: list[str]) -> torch.Tensor:
        """
        Encodes a list of phoneme symbols into a LongTensor of IDs.
        Strips stress if needed for compatibility.
        """
        if self.tokenizer:
            # Clean phonemes: strip stress (digits at end) for many models
            # e.g., 'OW1' -> 'OW'
            cleaned_phonemes = []
            for p in phonemes:
                # If the symbol is like 'AA0', 'AA1', and not in our cached symbol list, try stripping the digit
                if p not in self._symbols and re.match(r'[A-Z]{1,2}[0-9]', p):
                    cleaned_phonemes.append(p[:-1])
                else:
                    cleaned_phonemes.append(p)
            
            try:
                # Use encode if the model uses symbols directly
                ids = self.tokenizer.encode(cleaned_phonemes)
            except:
                # Fallback: join and use text_to_ids 
                text = "".join(cleaned_phonemes)
                ids = self.tokenizer.text_to_ids(text)
                
            return torch.LongTensor(ids)
        return torch.LongTensor([])

    def decode(self, ids: torch.Tensor):
        if self.tokenizer:
            return self.tokenizer.ids_to_text(ids.tolist())
        return ""
