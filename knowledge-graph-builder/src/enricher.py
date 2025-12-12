"""
Enricher Module.
Enriches triples and nodes with additional textual descriptions and metadata.
"""

from typing import Dict, List
import pandas as pd
from pathlib import Path
import json

from .entity_resolution import EntityResolver
from .predicate_mapper import PredicateMapper


class TripleEnricher:
    """Enriches knowledge graph triples with canonical IDs and descriptions."""
    
    def __init__(self, entity_resolver: EntityResolver):
        """
        Initialize triple enricher.
        
        Args:
            entity_resolver: Configured entity resolver with canonical nodes
        """
        self.resolver = entity_resolver
        self.predicate_mapper = PredicateMapper()
    
    def enrich_triples(self, triples_df: pd.DataFrame) -> pd.DataFrame:
        """
        Enrich triples with canonical IDs and mapped predicates.
        
        Args:
            triples_df: DataFrame with raw triples
        
        Returns:
            Enriched DataFrame with canonical subjects and objects
        """
        print("Enriching triples with canonical IDs and mapped predicates...")
        
        enriched_df = triples_df.copy()
        
        # Map subjects to canonical IDs
        print("  Mapping subjects to canonical IDs...")
        enriched_df['canonical_subject'] = enriched_df['subject'].apply(
            lambda x: self.resolver.get_canonical_id(x)
        )
        
        # Map objects to canonical IDs
        print("  Mapping objects to canonical IDs...")
        enriched_df['canonical_object'] = enriched_df['object'].apply(
            lambda x: self.resolver.get_canonical_id(x)
        )
        
        # Map predicates to canonical forms
        print("  Mapping predicates to canonical forms...")
        enriched_df['canonical_predicate'] = enriched_df['predicate'].apply(
            lambda x: self.predicate_mapper.map_predicate(x)
        )
        
        # Add subject and object descriptions
        print("  Adding entity descriptions...")
        enriched_df['subject_description'] = enriched_df['canonical_subject'].apply(
            lambda x: self._get_node_description(x)
        )
        enriched_df['object_description'] = enriched_df['canonical_object'].apply(
            lambda x: self._get_node_description(x)
        )
        
        # Update metadata with enrichment info
        print("  Updating metadata...")
        enriched_df['metadata_json'] = enriched_df.apply(
            lambda row: self._enrich_metadata(row),
            axis=1
        )
        
        print(f"✓ Enriched {len(enriched_df)} triples")
        return enriched_df
    
    def _get_node_description(self, canonical_id: str) -> str:
        """
        Get textual description for a canonical node.
        
        Args:
            canonical_id: Canonical node ID
        
        Returns:
            Node description
        """
        node = self.resolver.canonical_nodes.get(canonical_id)
        if node:
            return node.definition
        return ""
    
    def _enrich_metadata(self, row: pd.Series) -> str:
        """
        Enrich metadata for a triple row.
        
        Args:
            row: DataFrame row
        
        Returns:
            JSON string with enriched metadata
        """
        # Parse existing metadata
        try:
            metadata = json.loads(row['metadata_json'])
        except (json.JSONDecodeError, KeyError):
            metadata = {}
        
        # Add enrichment information
        metadata['enriched'] = True
        metadata['canonical_subject'] = row['canonical_subject']
        metadata['canonical_object'] = row['canonical_object']
        metadata['canonical_predicate'] = row['canonical_predicate']
        metadata['original_subject'] = row['subject']
        metadata['original_object'] = row['object']
        metadata['original_predicate'] = row['predicate']
        
        return json.dumps(metadata)
    
    def create_enriched_triple_format(self, enriched_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create final enriched triple format with canonical IDs as primary identifiers.
        
        Args:
            enriched_df: Enriched DataFrame
        
        Returns:
            DataFrame in final enriched format
        """
        final_df = pd.DataFrame({
            'subject': enriched_df['canonical_subject'],
            'predicate': enriched_df['canonical_predicate'],
            'object': enriched_df['canonical_object'],
            'source': enriched_df['source'],
            'confidence': enriched_df['confidence'],
            'metadata_json': enriched_df['metadata_json']
        })
        
        # Remove duplicate triples after canonicalization
        initial_count = len(final_df)
        final_df = final_df.drop_duplicates(subset=['subject', 'predicate', 'object'])
        removed_count = initial_count - len(final_df)
        
        if removed_count > 0:
            print(f"  Removed {removed_count} duplicate triples after canonicalization")
        
        return final_df
    
    def save_enriched_triples(self, enriched_df: pd.DataFrame, output_path: Path) -> None:
        """
        Save enriched triples to TSV file.
        
        Args:
            enriched_df: Enriched DataFrame
            output_path: Path to output file
        """
        final_df = self.create_enriched_triple_format(enriched_df)
        final_df.to_csv(output_path, sep='\t', index=False, encoding='utf-8')
        print(f"✓ Saved {len(final_df)} enriched triples to {output_path}")


class NodeTextGenerator:
    """Generates comprehensive text representations for nodes for embedding."""
    
    def __init__(self, entity_resolver: EntityResolver):
        """
        Initialize node text generator.
        
        Args:
            entity_resolver: Configured entity resolver
        """
        self.resolver = entity_resolver
    
    def generate_node_texts(self) -> Dict[str, str]:
        """
        Generate text representations for all canonical nodes.
        
        Returns:
            Dictionary mapping canonical IDs to text descriptions
        """
        print("Generating text representations for nodes...")
        
        node_texts = {}
        
        for canonical_id, node in self.resolver.canonical_nodes.items():
            text = self._generate_text(node)
            node_texts[canonical_id] = text
        
        print(f"✓ Generated text for {len(node_texts)} nodes")
        return node_texts
    
    def _generate_text(self, node) -> str:
        """
        Generate comprehensive text representation for a node.
        
        Args:
            node: CanonicalNode object
        
        Returns:
            Text representation
        """
        # Combine primary name, aliases, and definition
        parts = []
        
        # Primary name (first alias)
        if node.aliases:
            parts.append(node.aliases[0])
        
        # Other aliases
        if len(node.aliases) > 1:
            other_aliases = ", ".join(node.aliases[1:4])  # Include up to 3 more
            parts.append(f"also known as: {other_aliases}")
        
        # Definition
        if node.definition:
            parts.append(node.definition)
        
        # POS tag context
        pos_names = {
            "n": "noun",
            "v": "verb",
            "a": "adjective",
            "r": "adverb",
            "s": "satellite adjective"
        }
        pos_name = pos_names.get(node.pos_tag, node.pos_tag)
        parts.append(f"({pos_name})")
        
        return " - ".join(parts)
    
    def save_node_texts(self, node_texts: Dict[str, str], output_path: Path) -> None:
        """
        Save node texts to JSON file.
        
        Args:
            node_texts: Dictionary of node texts
            output_path: Path to output file
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(node_texts, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved node texts to {output_path}")


if __name__ == "__main__":
    from .config import (
        TRIPLES_WORDNET_FILE, 
        TRIPLES_ENRICHED_FILE,
        PROCESSED_DATA_DIR
    )
    from .wordnet_loader import WordNetLoader
    
    # Load WordNet and create entity resolver
    print("Loading WordNet and resolving entities...")
    loader = WordNetLoader()
    loader.load_all_synsets()
    
    resolver = EntityResolver(loader)
    resolver.resolve_entities()
    
    # Load raw triples
    print("\nLoading raw triples...")
    triples_df = pd.read_csv(TRIPLES_WORDNET_FILE, sep='\t')
    print(f"  Loaded {len(triples_df)} raw triples")
    
    # Enrich triples
    enricher = TripleEnricher(resolver)
    enriched_df = enricher.enrich_triples(triples_df)
    enricher.save_enriched_triples(enriched_df, TRIPLES_ENRICHED_FILE)
    
    # Generate node texts
    text_generator = NodeTextGenerator(resolver)
    node_texts = text_generator.generate_node_texts()
    text_generator.save_node_texts(
        node_texts,
        PROCESSED_DATA_DIR / "node_texts.json"
    )
    
    print("\nExample enriched triples:")
    final_df = enricher.create_enriched_triple_format(enriched_df)
    print(final_df.head())
