"""
Grapheme-to-Phoneme (G2P) module using g2p-en.
"""
from g2p_en import G2p
import re

# Initialize the G2P model
_g2p = G2p()

def text_to_phonemes(text: str) -> list[str]:
    """
    Converts input text to a list of ARPAbet phonemes.
    Example: "Hello world" -> ["HH", "AH0", "L", "OW1", " ", "W", "ER1", "L", "D"]
    """
    # Clean text: remove extra whitespace and non-standard characters
    text = text.strip()
    # Use g2p-en to produce phonemes
    phonemes = _g2p(text)
    
    # Optional: Filter out punctuation or keep as tokens depending on model needs
    # For now, we return exactly what g2p-en provides
    return phonemes

if __name__ == "__main__":
    test_text = "Hello world"
    print(f"Original: {test_text}")
    print(f"Phonemes: {text_to_phonemes(test_text)}")
