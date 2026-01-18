"""
WordNet Loader Module.
Downloads and extracts WordNet data via NLTK, providing structured access to synsets and relations.
"""

from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass
import nltk
from nltk.corpus import wordnet as wn
from pathlib import Path
import json


@dataclass
class Synset:
    """Represents a WordNet synset with all relevant information."""
    id: str
    name: str
    pos: str  # Part of speech
    lemmas: List[str]
    definition: str
    examples: List[str]
    hypernyms: List[str]
    hyponyms: List[str]
    meronyms: List[str]
    holonyms: List[str]
    similar_to: List[str]
    also_see: List[str]
    
    def to_dict(self) -> Dict:
        """Convert synset to dictionary representation."""
        return {
            "id": self.id,
            "name": self.name,
            "pos": self.pos,
            "lemmas": self.lemmas,
            "definition": self.definition,
            "examples": self.examples,
            "hypernyms": self.hypernyms,
            "hyponyms": self.hyponyms,
            "meronyms": self.meronyms,
            "holonyms": self.holonyms,
            "similar_to": self.similar_to,
            "also_see": self.also_see
        }


class WordNetLoader:
    """Loads and processes WordNet corpus data."""
    
    def __init__(self, download_if_missing: bool = True):
        """
        Initialize WordNet loader.
        
        Args:
            download_if_missing: If True, automatically download WordNet if not present
        """
        self.download_if_missing = download_if_missing
        self.synsets: Dict[str, Synset] = {}
        
        if download_if_missing:
            self._ensure_wordnet_downloaded()
    
    def _ensure_wordnet_downloaded(self) -> None:
        """Download WordNet corpus if not already present."""
        try:
            # Try to access WordNet
            wn.synsets('test')
            print("✓ WordNet corpus already available")
        except LookupError:
            print("Downloading WordNet corpus...")
            nltk.download('wordnet', quiet=False)
            nltk.download('omw-1.4', quiet=False)  # Open Multilingual WordNet
            print("✓ WordNet corpus downloaded successfully")
    
    def load_all_synsets(self) -> Dict[str, Synset]:
        """
        Load all WordNet synsets with their relations.
        
        Returns:
            Dictionary mapping synset IDs to Synset objects
        """
        print("Loading WordNet synsets...")
        
        all_synsets = list(wn.all_synsets())
        total = len(all_synsets)
        
        for idx, synset in enumerate(all_synsets):
            if idx % 5000 == 0:
                print(f"  Processing synset {idx}/{total}...")
            
            synset_id = f"wn:{synset.name()}"
            
            # Extract lemmas
            lemmas = [lemma.name().replace('_', ' ') for lemma in synset.lemmas()]
            
            # Extract relations
            hypernyms = [f"wn:{h.name()}" for h in synset.hypernyms()]
            hyponyms = [f"wn:{h.name()}" for h in synset.hyponyms()]
            
            # Meronyms (parts)
            meronyms = []
            meronyms.extend([f"wn:{m.name()}" for m in synset.part_meronyms()])
            meronyms.extend([f"wn:{m.name()}" for m in synset.substance_meronyms()])
            meronyms.extend([f"wn:{m.name()}" for m in synset.member_meronyms()])
            
            # Holonyms (wholes)
            holonyms = []
            holonyms.extend([f"wn:{h.name()}" for h in synset.part_holonyms()])
            holonyms.extend([f"wn:{h.name()}" for h in synset.substance_holonyms()])
            holonyms.extend([f"wn:{h.name()}" for h in synset.member_holonyms()])
            
            # Similar and related
            similar_to = [f"wn:{s.name()}" for s in synset.similar_tos()]
            also_see = [f"wn:{a.name()}" for a in synset.also_sees()]
            
            # Create Synset object
            synset_obj = Synset(
                id=synset_id,
                name=synset.name(),
                pos=synset.pos(),
                lemmas=lemmas,
                definition=synset.definition(),
                examples=synset.examples(),
                hypernyms=hypernyms,
                hyponyms=hyponyms,
                meronyms=meronyms,
                holonyms=holonyms,
                similar_to=similar_to,
                also_see=also_see
            )
            
            self.synsets[synset_id] = synset_obj
        
        print(f"✓ Loaded {len(self.synsets)} synsets from WordNet")
        return self.synsets
    
    def get_synset(self, synset_id: str) -> Optional[Synset]:
        """
        Retrieve a specific synset by ID.
        
        Args:
            synset_id: WordNet synset ID (e.g., "wn:dog.n.01")
        
        Returns:
            Synset object or None if not found
        """
        return self.synsets.get(synset_id)
    
    def search_synsets(self, term: str, pos: Optional[str] = None) -> List[Synset]:
        """
        Search for synsets matching a term.
        
        Args:
            term: Search term
            pos: Part of speech filter (n, v, a, r)
        
        Returns:
            List of matching Synset objects
        """
        wn_synsets = wn.synsets(term, pos=pos)
        results = []
        
        for synset in wn_synsets:
            synset_id = f"wn:{synset.name()}"
            if synset_id in self.synsets:
                results.append(self.synsets[synset_id])
        
        return results
    
    def get_statistics(self) -> Dict[str, int]:
        """
        Get statistics about loaded WordNet data.
        
        Returns:
            Dictionary with counts of various elements
        """
        stats = {
            "total_synsets": len(self.synsets),
            "total_lemmas": sum(len(s.lemmas) for s in self.synsets.values()),
            "total_hypernyms": sum(len(s.hypernyms) for s in self.synsets.values()),
            "total_hyponyms": sum(len(s.hyponyms) for s in self.synsets.values()),
            "total_meronyms": sum(len(s.meronyms) for s in self.synsets.values()),
            "total_holonyms": sum(len(s.holonyms) for s in self.synsets.values()),
        }
        
        # Count by POS
        pos_counts = {"n": 0, "v": 0, "a": 0, "r": 0, "s": 0}
        for synset in self.synsets.values():
            pos_counts[synset.pos] = pos_counts.get(synset.pos, 0) + 1
        
        stats["pos_counts"] = pos_counts
        
        return stats
    
    def save_synsets(self, output_path: Path) -> None:
        """
        Save all synsets to JSON file.
        
        Args:
            output_path: Path to output JSON file
        """
        data = {sid: synset.to_dict() for sid, synset in self.synsets.items()}
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved {len(self.synsets)} synsets to {output_path}")


if __name__ == "__main__":
    # Test the loader
    loader = WordNetLoader()
    synsets = loader.load_all_synsets()
    
    # Print statistics
    stats = loader.get_statistics()
    print("\nWordNet Statistics:")
    for key, value in stats.items():
        if key != "pos_counts":
            print(f"  {key}: {value}")
    
    print("\n  POS Distribution:")
    for pos, count in stats["pos_counts"].items():
        pos_names = {"n": "nouns", "v": "verbs", "a": "adjectives", "r": "adverbs", "s": "satellite"}
        print(f"    {pos_names.get(pos, pos)}: {count}")
    
    # Example search
    print("\nExample search for 'dog':")
    dog_synsets = loader.search_synsets("dog", pos="n")
    for synset in dog_synsets[:3]:
        print(f"  {synset.id}: {synset.definition}")
