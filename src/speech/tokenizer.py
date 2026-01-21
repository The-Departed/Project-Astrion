"""
Phoneme Tokenizer.
Maps phoneme symbols and punctuation to integer IDs.
"""

from typing import List, Dict

# Arpabet phonemes + standard punctuation
# This list is typical for FastSpeech/Tacotron style models
PHONEMES = [
    'AA', 'AA0', 'AA1', 'AA2', 'AE', 'AE0', 'AE1', 'AE2', 'AH', 'AH0', 'AH1', 'AH2',
    'AO', 'AO0', 'AO1', 'AO2', 'AW', 'AW0', 'AW1', 'AW2', 'AY', 'AY0', 'AY1', 'AY2',
    'B', 'CH', 'D', 'DH', 'EH', 'EH0', 'EH1', 'EH2', 'ER', 'ER0', 'ER1', 'ER2',
    'EY', 'EY0', 'EY1', 'EY2', 'F', 'G', 'HH', 'IH', 'IH0', 'IH1', 'IH2', 'IY',
    'IY0', 'IY1', 'IY2', 'JH', 'K', 'L', 'M', 'N', 'NG', 'OW', 'OW0', 'OW1', 'OW2',
    'OY', 'OY0', 'OY1', 'OY2', 'P', 'R', 'S', 'SH', 'T', 'TH', 'UH', 'UH0', 'UH1',
    'UH2', 'UW', 'UW0', 'UW1', 'UW2', 'V', 'W', 'Y', 'Z', 'ZH'
]

# Punctuation and special tokens
SPECIALS = ['PAD', 'EOS', ' ', '.', '!', '?', ',', '-', '(', ')']

# Full vocabulary
VOCAB = SPECIALS + PHONEMES
_symbol_to_id = {s: i for i, s in enumerate(VOCAB)}
_id_to_symbol = {i: s for i, s in enumerate(VOCAB)}

class PhonemeTokenizer:
    """
    Tokenizer to convert phoneme lists into integer sequences.
    """
    def __init__(self):
        self.vocab_size = len(VOCAB)
        self.pad_id = _symbol_to_id['PAD']
        self.eos_id = _symbol_to_id['EOS']

    def encode(self, phonemes: List[str]) -> List[int]:
        """Convert symbols to IDs."""
        ids = []
        for p in phonemes:
            if p in _symbol_to_id:
                ids.append(_symbol_to_id[p])
            else:
                # Handle unknown phonemes or variants
                ids.append(_symbol_to_id.get(' ', 0))
        return ids

    def decode(self, ids: List[int]) -> List[str]:
        """Convert IDs back to symbols (mostly for debugging)."""
        return [_id_to_symbol.get(i, '<UNK>') for i in ids]

if __name__ == "__main__":
    tokenizer = PhonemeTokenizer()
    test_phonemes = ['HH', 'AH0', 'L', 'OW1', ' ', 'W', 'ER1', 'L', 'D', '!']
    encoded = tokenizer.encode(test_phonemes)
    print(f"Phonemes: {test_phonemes}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {tokenizer.decode(encoded)}")
