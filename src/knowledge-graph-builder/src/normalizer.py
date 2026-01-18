"""
Normalizer Module.
Provides text normalization utilities for entity resolution and canonicalization.
"""

import re
from typing import List, Set
import unicodedata


class TextNormalizer:
    """Normalizes text for consistent entity representation."""
    
    def __init__(self):
        """Initialize normalizer with stopwords and patterns."""
        # Common stopwords to remove in some contexts
        self.stopwords = {
            'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for',
            'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were'
        }
        
        # Pattern for splitting camelCase and snake_case
        self.split_pattern = re.compile(r'[_\s\-]+')
    
    def normalize(self, text: str, 
                  lowercase: bool = True,
                  remove_punctuation: bool = True,
                  remove_stopwords: bool = False,
                  remove_digits: bool = False) -> str:
        """
        Normalize text with various options.
        
        Args:
            text: Input text
            lowercase: Convert to lowercase
            remove_punctuation: Remove punctuation marks
            remove_stopwords: Remove common stopwords
            remove_digits: Remove numeric digits
        
        Returns:
            Normalized text
        """
        if not text:
            return ""
        
        # Unicode normalization
        text = unicodedata.normalize('NFKD', text)
        
        # Replace underscores and hyphens with spaces
        text = self.split_pattern.sub(' ', text)
        
        # Lowercase
        if lowercase:
            text = text.lower()
        
        # Remove digits
        if remove_digits:
            text = re.sub(r'\d+', '', text)
        
        # Remove punctuation
        if remove_punctuation:
            text = re.sub(r'[^\w\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove stopwords
        if remove_stopwords:
            words = text.split()
            words = [w for w in words if w not in self.stopwords]
            text = ' '.join(words)
        
        return text.strip()
    
    def normalize_entity_name(self, name: str) -> str:
        """
        Normalize entity name for canonicalization.
        This is the standard normalization for creating canonical IDs.
        
        Args:
            name: Entity name
        
        Returns:
            Normalized name
        """
        return self.normalize(
            name,
            lowercase=True,
            remove_punctuation=True,
            remove_stopwords=False,
            remove_digits=False
        )
    
    def extract_tokens(self, text: str) -> List[str]:
        """
        Extract normalized tokens from text.
        
        Args:
            text: Input text
        
        Returns:
            List of normalized tokens
        """
        normalized = self.normalize(text)
        tokens = normalized.split()
        return tokens
    
    def create_canonical_id(self, text: str, prefix: str = "cn") -> str:
        """
        Create a canonical identifier from text.
        
        Args:
            text: Input text
            prefix: Prefix for the ID (default: "cn" for canonical node)
        
        Returns:
            Canonical ID string
        """
        normalized = self.normalize_entity_name(text)
        # Replace spaces with underscores
        normalized = normalized.replace(' ', '_')
        # Ensure valid identifier
        normalized = re.sub(r'[^\w]', '', normalized)
        
        return f"{prefix}:{normalized}"
    
    def calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate simple token-based similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
        
        Returns:
            Similarity score between 0 and 1
        """
        tokens1 = set(self.extract_tokens(text1))
        tokens2 = set(self.extract_tokens(text2))
        
        if not tokens1 or not tokens2:
            return 0.0
        
        intersection = tokens1 & tokens2
        union = tokens1 | tokens2
        
        # Jaccard similarity
        return len(intersection) / len(union)
    
    def are_similar(self, text1: str, text2: str, threshold: float = 0.7) -> bool:
        """
        Check if two texts are similar above a threshold.
        
        Args:
            text1: First text
            text2: Second text
            threshold: Similarity threshold (0-1)
        
        Returns:
            True if similarity exceeds threshold
        """
        return self.calculate_similarity(text1, text2) >= threshold


class SynsetNormalizer:
    """Specialized normalizer for WordNet synsets."""
    
    def __init__(self):
        """Initialize synset normalizer."""
        self.text_normalizer = TextNormalizer()
    
    def normalize_synset_name(self, synset_name: str) -> str:
        """
        Normalize WordNet synset name.
        
        Example: "dog.n.01" -> "dog"
        
        Args:
            synset_name: WordNet synset name
        
        Returns:
            Normalized base lemma
        """
        # Extract lemma (part before first dot)
        if '.' in synset_name:
            lemma = synset_name.split('.')[0]
        else:
            lemma = synset_name
        
        return self.text_normalizer.normalize_entity_name(lemma)
    
    def normalize_lemma_list(self, lemmas: List[str]) -> List[str]:
        """
        Normalize a list of lemmas.
        
        Args:
            lemmas: List of lemma strings
        
        Returns:
            List of normalized lemmas
        """
        normalized = []
        for lemma in lemmas:
            norm = self.text_normalizer.normalize_entity_name(lemma)
            if norm and norm not in normalized:
                normalized.append(norm)
        
        return normalized
    
    def find_common_lemma(self, lemma_lists: List[List[str]]) -> str:
        """
        Find the most common lemma across multiple synsets.
        
        Args:
            lemma_lists: List of lemma lists from different synsets
        
        Returns:
            Most common lemma
        """
        # Count occurrences
        lemma_counts = {}
        for lemmas in lemma_lists:
            normalized = self.normalize_lemma_list(lemmas)
            for lemma in normalized:
                lemma_counts[lemma] = lemma_counts.get(lemma, 0) + 1
        
        if not lemma_counts:
            return "unknown"
        
        # Return most common (and shortest if tie)
        max_count = max(lemma_counts.values())
        candidates = [l for l, c in lemma_counts.items() if c == max_count]
        return min(candidates, key=len)


if __name__ == "__main__":
    # Test normalizer
    normalizer = TextNormalizer()
    
    test_cases = [
        "domestic_dog",
        "Canis-familiaris",
        "DOG BREED",
        "the quick brown fox",
    ]
    
    print("Text Normalization Examples:")
    for text in test_cases:
        normalized = normalizer.normalize_entity_name(text)
        canonical_id = normalizer.create_canonical_id(text)
        print(f"  {text:30} -> {normalized:20} -> {canonical_id}")
    
    # Test similarity
    print("\nSimilarity Examples:")
    pairs = [
        ("dog", "domestic dog"),
        ("car", "automobile"),
        ("cat", "dog"),
    ]
    
    for text1, text2 in pairs:
        sim = normalizer.calculate_similarity(text1, text2)
        print(f"  '{text1}' vs '{text2}': {sim:.2f}")
