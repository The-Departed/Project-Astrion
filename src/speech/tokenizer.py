"""
Phoneme Tokenizer to map ARPAbet phonemes to integer IDs.
"""
import torch

# Standard set of ARPAbet phonemes + specials
# Note: Should match the training data vocabulary.
_PAD = "_"
_PUNCTUATION = '!\'(),-.:;? '
_ARPABET = [
    'AA', 'AA0', 'AA1', 'AA2', 'AE', 'AE0', 'AE1', 'AE2', 'AH', 'AH0', 'AH1', 'AH2',
    'AO', 'AO0', 'AO1', 'AO2', 'AW', 'AW0', 'AW1', 'AW2', 'AY', 'AY0', 'AY1', 'AY2',
    'B', 'CH', 'D', 'DH', 'EH', 'EH0', 'EH1', 'EH2', 'ER', 'ER0', 'ER1', 'ER2',
    'EY', 'EY0', 'EY1', 'EY2', 'F', 'G', 'HH', 'IH', 'IH0', 'IH1', 'IH2', 'IY',
    'IY0', 'IY1', 'IY2', 'JH', 'K', 'L', 'M', 'N', 'NG', 'OW', 'OW0', 'OW1', 'OW2',
    'OY', 'OY0', 'OY1', 'OY2', 'P', 'R', 'S', 'SH', 'T', 'TH', 'UH', 'UH0', 'UH1',
    'UH2', 'UW', 'UW0', 'UW1', 'UW2', 'V', 'W', 'Y', 'Z', 'ZH'
]

SYMBOLS = [_PAD] + list(_PUNCTUATION) + _ARPABET

class PhonemeTokenizer:
    def __init__(self):
        self._symbol_to_id = {s: i for i, s in enumerate(SYMBOLS)}
        self._id_to_symbol = {i: s for i, s in enumerate(SYMBOLS)}
        self.vocab_size = len(SYMBOLS)

    def encode(self, phonemes: list[str]) -> torch.Tensor:
        """
        Encodes a list of phonemes into a LongTensor of IDs.
        """
        ids = []
        for p in phonemes:
            if p in self._symbol_to_id:
                ids.append(self._symbol_to_id[p])
            else:
                # Fallback to space or skip if unknown
                ids.append(self._symbol_to_id.get(' ', 1))
        return torch.LongTensor(ids)

    def decode(self, ids: torch.Tensor) -> list[str]:
        """
        Decodes a tensor of IDs back into phonemes.
        """
        return [self._id_to_symbol[int(i)] for i in ids]

if __name__ == "__main__":
    tokenizer = PhonemeTokenizer()
    test_phons = ["HH", "AH0", "L", "OW1", " ", "W", "ER1", "L", "D"]
    encoded = tokenizer.encode(test_phons)
    print(f"Encoded: {encoded}")
    print(f"Decoded: {tokenizer.decode(encoded)}")
