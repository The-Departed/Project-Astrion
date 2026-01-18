"""
Predicate Mapper Module.
Maps source-specific predicates to canonical predicate vocabulary.
"""

from typing import Dict, Set, Optional
from .config import PREDICATE_MAPPING


class PredicateMapper:
    """Maps predicates from various sources to canonical forms."""
    
    def __init__(self, custom_mappings: Optional[Dict[str, str]] = None):
        """
        Initialize predicate mapper.
        
        Args:
            custom_mappings: Optional additional mappings to merge with defaults
        """
        self.mappings = PREDICATE_MAPPING.copy()
        
        if custom_mappings:
            self.mappings.update(custom_mappings)
        
        # Create reverse mapping for lookup
        self.reverse_mappings = {}
        for source, canonical in self.mappings.items():
            if canonical not in self.reverse_mappings:
                self.reverse_mappings[canonical] = []
            self.reverse_mappings[canonical].append(source)
    
    def map_predicate(self, predicate: str, source: str = "wordnet") -> str:
        """
        Map a source predicate to its canonical form.
        
        Args:
            predicate: Source-specific predicate
            source: Source name (for future multi-source support)
        
        Returns:
            Canonical predicate
        """
        # Direct mapping
        if predicate in self.mappings:
            return self.mappings[predicate]
        
        # If already canonical, return as-is
        if predicate in self.reverse_mappings:
            return predicate
        
        # Default: keep original but normalize case
        return predicate.title().replace(' ', '')
    
    def is_canonical(self, predicate: str) -> bool:
        """
        Check if a predicate is already in canonical form.
        
        Args:
            predicate: Predicate to check
        
        Returns:
            True if canonical
        """
        return predicate in self.reverse_mappings
    
    def get_source_predicates(self, canonical: str) -> list[str]:
        """
        Get all source predicates that map to a canonical predicate.
        
        Args:
            canonical: Canonical predicate
        
        Returns:
            List of source predicates
        """
        return self.reverse_mappings.get(canonical, [])
    
    def get_all_canonical_predicates(self) -> Set[str]:
        """
        Get set of all canonical predicates.
        
        Returns:
            Set of canonical predicate names
        """
        return set(self.reverse_mappings.keys())
    
    def add_mapping(self, source_predicate: str, canonical_predicate: str) -> None:
        """
        Add a new predicate mapping.
        
        Args:
            source_predicate: Source-specific predicate
            canonical_predicate: Canonical form
        """
        self.mappings[source_predicate] = canonical_predicate
        
        if canonical_predicate not in self.reverse_mappings:
            self.reverse_mappings[canonical_predicate] = []
        
        if source_predicate not in self.reverse_mappings[canonical_predicate]:
            self.reverse_mappings[canonical_predicate].append(source_predicate)
    
    def get_predicate_hierarchy(self) -> Dict[str, list]:
        """
        Get hierarchical organization of predicates by category.
        
        Returns:
            Dictionary organizing predicates by semantic category
        """
        hierarchy = {
            "taxonomic": [],
            "partonomic": [],
            "similarity": [],
            "causation": [],
            "other": []
        }
        
        # Categorize canonical predicates
        for canonical in self.get_all_canonical_predicates():
            canonical_lower = canonical.lower()
            
            if 'isa' in canonical_lower or 'childof' in canonical_lower:
                hierarchy["taxonomic"].append(canonical)
            elif 'part' in canonical_lower or 'member' in canonical_lower or 'contains' in canonical_lower or 'madeof' in canonical_lower:
                hierarchy["partonomic"].append(canonical)
            elif 'similar' in canonical_lower or 'related' in canonical_lower:
                hierarchy["similarity"].append(canonical)
            elif 'cause' in canonical_lower or 'entail' in canonical_lower:
                hierarchy["causation"].append(canonical)
            else:
                hierarchy["other"].append(canonical)
        
        return hierarchy


def apply_predicate_mapping(triples_df, predicate_column: str = 'predicate') -> None:
    """
    Apply predicate mapping to a DataFrame of triples in-place.
    
    Args:
        triples_df: DataFrame with triple data
        predicate_column: Name of the predicate column
    """
    mapper = PredicateMapper()
    triples_df[predicate_column] = triples_df[predicate_column].apply(mapper.map_predicate)


if __name__ == "__main__":
    # Test predicate mapper
    mapper = PredicateMapper()
    
    print("Predicate Mapping Examples:")
    test_predicates = [
        "hypernym",
        "hyponym",
        "meronym",
        "holonym",
        "similar_to",
        "part_meronym",
        "substance_holonym",
        "unknown_predicate"
    ]
    
    for pred in test_predicates:
        canonical = mapper.map_predicate(pred)
        print(f"  {pred:25} -> {canonical}")
    
    print("\nCanonical Predicates:")
    for canonical in sorted(mapper.get_all_canonical_predicates()):
        sources = mapper.get_source_predicates(canonical)
        print(f"  {canonical:20} <- {', '.join(sources)}")
    
    print("\nPredicate Hierarchy:")
    hierarchy = mapper.get_predicate_hierarchy()
    for category, predicates in hierarchy.items():
        if predicates:
            print(f"  {category.upper()}:")
            for pred in sorted(predicates):
                print(f"    - {pred}")
