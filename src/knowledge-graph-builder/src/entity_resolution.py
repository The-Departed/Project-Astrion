"""
Entity Resolution Module.
Performs entity resolution and canonicalization to merge synonymous entities.
"""

from typing import Dict, List, Set, Tuple
from dataclasses import dataclass
import pandas as pd
from pathlib import Path
import json
from collections import defaultdict

from .normalizer import TextNormalizer, SynsetNormalizer
from .wordnet_loader import WordNetLoader, Synset
from .config import NODE_COLUMNS


@dataclass
class CanonicalNode:
    """Represents a canonicalized entity node."""
    canonical_id: str
    aliases: List[str]
    definition: str
    pos_tag: str
    source_ids: List[str]
    metadata: Dict
    
    def to_dict(self) -> Dict:
        """Convert to dictionary representation."""
        return {
            "canonical_id": self.canonical_id,
            "aliases": json.dumps(self.aliases),
            "definition": self.definition,
            "pos_tag": self.pos_tag,
            "source_ids": json.dumps(self.source_ids),
            "metadata_json": json.dumps(self.metadata)
        }


class EntityResolver:
    """Resolves and canonicalizes entities from multiple synsets."""
    
    def __init__(self, wordnet_loader: WordNetLoader = None):
        """
        Initialize entity resolver.
        
        Args:
            wordnet_loader: Optional Loaded WordNet data
        """
        self.wordnet_loader = wordnet_loader
        self.framenet_loader = None
        self.framenet_loader = None
        self.atomic_loader = None
        self.conceptnet_loader = None
        
        self.text_normalizer = TextNormalizer()
        self.synset_normalizer = SynsetNormalizer()
        self.canonical_nodes: Dict[str, CanonicalNode] = {}
        self.synset_to_canonical: Dict[str, str] = {}
    
    def register_framenet_loader(self, loader) -> None:
        """Register FrameNet loader."""
        self.framenet_loader = loader
        
    def register_atomic_loader(self, loader) -> None:
        """Register ATOMIC loader."""
        self.atomic_loader = loader
        
    def register_conceptnet_loader(self, loader) -> None:
        """Register ConceptNet loader."""
        self.conceptnet_loader = loader
    
    def resolve_entities(self) -> Dict[str, CanonicalNode]:
        """
        Perform entity resolution on all loaded synsets.
        
        Returns:
            Dictionary mapping canonical IDs to CanonicalNode objects
        """
        print("Performing entity resolution and canonicalization...")
        
        # Group synsets by normalized lemma
        lemma_groups = self._group_by_lemma()
        
        print(f"  Found {len(lemma_groups)} unique lemma groups")
        
        # Create canonical nodes from groups
        for idx, (normalized_lemma, synset_ids) in enumerate(lemma_groups.items()):
            if idx % 1000 == 0:
                print(f"  Processing group {idx}/{len(lemma_groups)}...")
            
            self._create_canonical_node(normalized_lemma, synset_ids)
        
        print(f"✓ Created {len(self.canonical_nodes)} canonical nodes")
        return self.canonical_nodes
    
    def _group_by_lemma(self) -> Dict[str, List[str]]:
        """
        Group synsets by their primary normalized lemma.
        
        Returns:
            Dictionary mapping normalized lemmas to synset ID lists
        """
        lemma_groups = defaultdict(list)
        
        if self.wordnet_loader:
            for synset_id, synset in self.wordnet_loader.synsets.items():
                # Get primary lemma (first one, typically most common)
                if synset.lemmas:
                    primary_lemma = synset.lemmas[0]
                    normalized = self.text_normalizer.normalize_entity_name(primary_lemma)
                    
                    # Create compound key with POS to avoid merging different word types
                    key = f"{normalized}_{synset.pos}"
                    lemma_groups[key].append(synset_id)
        
        if self.framenet_loader:
            for frame_id, frame in self.framenet_loader.frames.items():
                # Use frame name as lemma for now
                if frame.name:
                    normalized = self.text_normalizer.normalize_entity_name(frame.name)
                    # Frames don't have standard POS, assume 'n' or generic
                    # Or keep them separate? Instructions say "Merge nodes".
                    # Let's try to match on exact name match primarily.
                    key = f"{normalized}_n" # forcing 'n' for frames to align with nouns?
                    # Or maybe unique key if we don't want aggressive merge yet:
                    # key = f"{normalized}_frame"
                    # Let's use 'n' to see if it merges with nouns.
                    lemma_groups[key].append(frame_id)
                    
        if self.atomic_loader:
             # Iterate through all indexed nodes (subjects and objects)
             for event_id, event in self.atomic_loader.event_map.items():
                 # For ATOMIC, 'event.event' contains the text representation
                 if event.event:
                     text = event.event
                     normalized = self.text_normalizer.normalize_entity_name(text)
                     
                     # Atomic nodes are typically events or short phrases.
                     # We'll use '_event' suffix or just keep 'atomic'
                     # To allow merging, if it's a simple phrase, maybe we should treat as 'n'?
                     # But "PersonX pays bill" is definitely not a noun synset.
                     # Let's use a distinct POS/Tag for now to avoid bad merges.
                     key = f"{normalized}_event"
                     
                     lemma_groups[key].append(event_id)
        
        if self.conceptnet_loader:
             # Iterate through all collected nodes (ConceptNet URIs)
             for node_uri in self.conceptnet_loader.nodes:
                 # node_uri is like /c/en/word or /c/en/phrase
                 # Extract the text part
                 parts = node_uri.strip('/').split('/')
                 if len(parts) >= 3 and parts[0] == 'c' and parts[1] == 'en':
                     text = parts[2].replace('_', ' ')
                     normalized = self.text_normalizer.normalize_entity_name(text)
                     
                     # ConceptNet nodes are usually concepts/nouns/adjectives
                     # Since we don't have explicit POS, we might default to 'n' for better merging with WordNet
                     # Or keep separate? If we want to connect with WordNet, we should try to match.
                     key = f"{normalized}_n"
                     lemma_groups[key].append(node_uri)

        
        return dict(lemma_groups)
    
    def _create_canonical_node(self, lemma_key: str, synset_ids: List[str]) -> None:
        """
        Create a canonical node from a group of synsets.
        
        Args:
            lemma_key: Normalized lemma key (includes POS)
            synset_ids: List of synset IDs in this group
        """
        # Extract POS from key
        parts = lemma_key.rsplit('_', 1)
        normalized_lemma = parts[0]
        pos = parts[1] if len(parts) > 1 else 'n'
        
        # Collect all lemmas and definitions
        all_lemmas = []
        definitions = []
        
        for synset_id in synset_ids:
            # Check WordNet
            if self.wordnet_loader:
                synset = self.wordnet_loader.get_synset(synset_id)
                if synset:
                    all_lemmas.extend(synset.lemmas)
                    if synset.definition:
                        definitions.append(synset.definition)
            
            # Check FrameNet
            if self.framenet_loader:
                frame = self.framenet_loader.get_frame(synset_id.replace("fn:", ""))
                if frame:
                    all_lemmas.append(frame.name)
                    if frame.definition:
                        definitions.append(frame.definition)
            
            # Check ATOMIC
            if self.atomic_loader:
                event = self.atomic_loader.get_event(synset_id)
                if event:
                    all_lemmas.append(event.event)
                    # Use category as pseudo-definition if needed, but usually empty definition
                    if event.category and event.category != "node":
                         definitions.append(f"ATOMIC event of type {event.category}")
            
            # Check ConceptNet
            if self.conceptnet_loader and synset_id.startswith("/c/"):
                # ConceptNet ID is the URI itself
                parts = synset_id.strip('/').split('/')
                if len(parts) >= 3:
                     text = parts[2].replace('_', ' ')
                     all_lemmas.append(text)
                     definitions.append("ConceptNet Concept")
        
        # Normalize and deduplicate aliases
        normalized_lemmas = self.synset_normalizer.normalize_lemma_list(all_lemmas)
        unique_aliases = list(dict.fromkeys(normalized_lemmas))  # Preserve order
        
        # Choose best definition (longest, most descriptive)
        if definitions:
            best_definition = max(definitions, key=len)
        else:
            best_definition = f"A {pos} in WordNet"
        
        # Create canonical ID
        canonical_id = self.text_normalizer.create_canonical_id(normalized_lemma, prefix="cn")
        
        # If multiple synsets, append POS to ensure uniqueness
        if len(synset_ids) > 1 or canonical_id in self.canonical_nodes:
            canonical_id = f"{canonical_id}_{pos}"
        
        # Create canonical node
        canonical_node = CanonicalNode(
            canonical_id=canonical_id,
            aliases=unique_aliases,
            definition=best_definition,
            pos_tag=pos,
            source_ids=synset_ids,
            metadata={
                "num_merged_synsets": len(synset_ids),
                "original_lemma_count": len(all_lemmas),
                "unique_alias_count": len(unique_aliases)
            }
        )
        
        self.canonical_nodes[canonical_id] = canonical_node
        
        # Update mapping
        for synset_id in synset_ids:
            self.synset_to_canonical[synset_id] = canonical_id
    
    def get_canonical_id(self, synset_id: str) -> str:
        """
        Get canonical ID for a synset ID.
        
        Args:
            synset_id: WordNet synset ID
        
        Returns:
            Canonical ID
        """
        return self.synset_to_canonical.get(synset_id, synset_id)
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert canonical nodes to pandas DataFrame.
        
        Returns:
            DataFrame with canonical node data
        """
        data = [node.to_dict() for node in self.canonical_nodes.values()]
        df = pd.DataFrame(data, columns=NODE_COLUMNS)
        return df
    
    def save_canonical_nodes(self, output_path: Path) -> None:
        """
        Save canonical nodes to TSV file.
        
        Args:
            output_path: Path to output TSV file
        """
        df = self.to_dataframe()
        df.to_csv(output_path, sep='\t', index=False, encoding='utf-8')
        print(f"✓ Saved {len(self.canonical_nodes)} canonical nodes to {output_path}")
    
    def save_mapping(self, output_path: Path) -> None:
        """
        Save synset-to-canonical mapping to JSON file.
        
        Args:
            output_path: Path to output JSON file
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.synset_to_canonical, f, indent=2)
        
        print(f"✓ Saved synset-to-canonical mapping to {output_path}")
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about entity resolution.
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            "total_canonical_nodes": len(self.canonical_nodes),
            "total_source_synsets": len(self.synset_to_canonical),
            "avg_synsets_per_node": len(self.synset_to_canonical) / len(self.canonical_nodes) if self.canonical_nodes else 0,
        }
        
        # Count nodes by POS
        pos_counts = defaultdict(int)
        for node in self.canonical_nodes.values():
            pos_counts[node.pos_tag] += 1
        
        stats["pos_distribution"] = dict(pos_counts)
        
        # Count aliases
        total_aliases = sum(len(node.aliases) for node in self.canonical_nodes.values())
        stats["total_aliases"] = total_aliases
        stats["avg_aliases_per_node"] = total_aliases / len(self.canonical_nodes) if self.canonical_nodes else 0
        
        return stats


if __name__ == "__main__":
    from .config import NODES_CANONICALIZED_FILE, PROCESSED_DATA_DIR
    
    # Load WordNet
    print("Loading WordNet...")
    loader = WordNetLoader()
    loader.load_all_synsets()
    
    # Perform entity resolution
    resolver = EntityResolver(loader)
    resolver.resolve_entities()
    
    # Save results
    resolver.save_canonical_nodes(NODES_CANONICALIZED_FILE)
    resolver.save_mapping(PROCESSED_DATA_DIR / "synset_to_canonical_mapping.json")
    
    # Print statistics
    stats = resolver.get_statistics()
    print("\nEntity Resolution Statistics:")
    for key, value in stats.items():
        if key != "pos_distribution":
            print(f"  {key}: {value}")
    
    print("\n  POS Distribution:")
    for pos, count in stats["pos_distribution"].items():
        print(f"    {pos}: {count}")
    
    # Show example
    print("\nExample canonical nodes:")
    df = resolver.to_dataframe()
    print(df.head())
