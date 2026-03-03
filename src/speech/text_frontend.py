"""
Text Frontend: NVIDIA English Cleaners

Normalizes raw text by expanding abbreviations, numbers, punctuation, and symbols
into a standardized format suitable for TTS models.

This preprocessing step ensures that the acoustic model (Tacotron 2) receives
properly formatted input text for optimal speech synthesis quality.

Key Functions:
- Expand abbreviations: "Dr." -> "Doctor"
- Convert numbers to words: "123" -> "one hundred twenty three"
- Normalize punctuation and special characters
- Standardize text format for neural TTS models
"""
import re
import inflect

# Initialize the inflect engine for number-to-word conversion
_inflect_engine = inflect.engine()

def expand_abbreviations(text: str) -> str:
    """
    Expand common English abbreviations.
    Example: "Dr. Smith" -> "Doctor Smith"
    """
    abbreviations = {
        r'\bDr\.': 'Doctor',
        r'\bMr\.': 'Mister',
        r'\bMrs\.': 'Misses',
        r'\bMs\.': 'Miss',
        r'\bProf\.': 'Professor',
        r'\bSt\.': 'Street',
        r'\bAve\.': 'Avenue',
        r'\bu\.s\.a\.': 'United States of America',
        r'\bu\.k\.': 'United Kingdom',
    }
    
    for abbrev, expansion in abbreviations.items():
        text = re.sub(abbrev, expansion, text, flags=re.IGNORECASE)
    
    return text


def expand_numbers(text: str) -> str:
    """
    Expand numbers to their word equivalents.
    Example: "123" -> "one hundred twenty three"
    """
    def replace_number(match):
        num_str = match.group(0)
        try:
            num = int(num_str)
            return _inflect_engine.number_to_words(num)
        except:
            return num_str
    
    # Replace sequences of digits
    text = re.sub(r'\b\d+\b', replace_number, text)
    return text


def expand_punctuation(text: str) -> str:
    """
    Expand punctuation marks to words and normalize spacing.
    Example: "Hello!" -> "Hello exclamation mark"
    """
    punctuation_map = {
        '!': ' exclamation mark ',
        '?': ' question mark ',
        '.': ' period ',
        ',': ' comma ',
        ';': ' semicolon ',
        ':': ' colon ',
        '"': ' quotation mark ',
        "'": ' apostrophe ',
        '-': ' dash ',
        '/': ' slash ',
    }
    
    for punct, expansion in punctuation_map.items():
        text = text.replace(punct, expansion)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def remove_symbols(text: str) -> str:
    """
    Remove special symbols that are not useful for TTS.
    Keeps letters, numbers, spaces, and common punctuation.
    """
    # Keep alphanumeric, spaces, and basic punctuation
    text = re.sub(r'[^a-zA-Z0-9\s\.\!\?\,\:\;\'\"-]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalize_text(text: str) -> str:
    """
    Full text normalization pipeline for TTS.
    
    Processing steps:
    1. Lowercase input
    2. Remove excess whitespace
    3. Expand abbreviations
    4. Expand numbers
    5. Expand punctuation
    6. Remove special symbols
    7. Final whitespace cleanup
    
    Example:
        "Hello, Dr. Smith! I have 5 apples." 
        -> "hello comma Doctor Smith exclamation mark I have five apples period"
    """
    # Step 1: Lowercase
    text = text.lower()
    
    # Step 2: Remove excess whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Step 3: Expand abbreviations
    text = expand_abbreviations(text)
    
    # Step 4: Expand numbers
    text = expand_numbers(text)
    
    # Step 5: Expand punctuation
    text = expand_punctuation(text)
    
    # Step 6: Remove special symbols
    text = remove_symbols(text)
    
    # Step 7: Final cleanup
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


if __name__ == "__main__":
    # Test cases
    test_cases = [
        "Hello, Dr. Smith!",
        "I have 5 apples and 3 oranges.",
        "The U.S.A. is great.",
        "Prof. Johnson said 'hello' on Tuesday, Jan. 1st.",
        "Call me at 555-1234",
    ]
    
    print("=" * 60)
    print("Text Frontend Normalization Tests")
    print("=" * 60)
    
    for original in test_cases:
        normalized = normalize_text(original)
        print(f"\nOriginal:   {original}")
        print(f"Normalized: {normalized}")
