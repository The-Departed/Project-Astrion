"""
Grapheme-to-Phoneme (G2P) conversion.
Converts raw text into a list of phonemes.
"""

from g2p_en import G2p
import re

# Initialize G2p once
_g2p = G2p()

def clean_text(text: str) -> str:
    """Basic text cleaning: remove multiple spaces, lowercase."""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def text_to_phonemes(text: str) -> list[str]:
    """
    Converts a string of text into a list of phonemes (ARPAbet).
    Example: "hello" -> ["HH", "AH0", "L", "OW1"]
    """
    cleaned = clean_text(text)
    # g2p-en handles numbers and some punctuation
    phonemes = _g2p(cleaned)
    # Filter out spaces and potentially punctuation if needed, 
    # but usually the tokenizer/model handles them differently.
    # For now, let's keep it pure phonemes/symbols.
    return phonemes

if __name__ == "__main__":
    test_text = "Hello world! This is a TTS test."
    print(f"Text: {test_text}")
    print(f"Phonemes: {text_to_phonemes(test_text)}")
