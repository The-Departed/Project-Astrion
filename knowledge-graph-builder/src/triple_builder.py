"""
Triple Builder Module.
Converts WordNet synsets and relations into standardized knowledge graph triples.
"""

from typing import Dict, List, Tuple, Set
from dataclasses import dataclass
import pandas as pd
from pathlib import Path
import json
from datetime import datetime

from .wordnet_loader import WordNetLoader, Synset
from .config import TRIPLE_COLUMNS, PROVENANCE_INFO


@dataclass
class Triple:
    """Represents a knowledge graph triple."""
    subject: str
    predicate: str
    object: str
    source: str
    confidence: float
    metadata: Dict
    
    def to_dict(self) -> Dict:
        """Convert triple to dictionary."""
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "source": self.source,
            "confidence": self.confidence,
            "metadata_json": json.dumps(self.metadata)
        }


class TripleBuilder:
    """Builds knowledge graph triples from WordNet synsets."""
    
    def __init__(self, wordnet_loader: WordNetLoader):
        """
        Initialize triple builder.
        
        Args:
            wordnet_loader: Loaded WordNet data
        """
        self.loader = wordnet_loader
        self.triples: List[Triple] = []
    
    def build_all_triples(self) -> List[Triple]:
        """
        Build triples from all loaded synsets.
        
        Returns:
            List of Triple objects
        """
        print("Building triples from WordNet synsets...")
        
        synsets = self.loader.synsets
        total = len(synsets)
        
        for idx, (synset_id, synset) in enumerate(synsets.items()):
            if idx % 5000 == 0:
                print(f"  Processing {idx}/{total} synsets...")
            
            # Build triples for this synset
            self._build_synset_triples(synset)
        
        print(f"✓ Built {len(self.triples)} triples from WordNet")
        return self.triples
    
    def _build_synset_triples(self, synset: Synset) -> None:
        """
        Build all triples for a single synset.
        
        Args:
            synset: Synset object to process
        """
        metadata = {
            **PROVENANCE_INFO,
            "timestamp": datetime.utcnow().isoformat(),
            "synset_name": synset.name,
            "pos": synset.pos
        }
        
        # Hypernym relations (IsA)
        for hypernym_id in synset.hypernyms:
            triple = Triple(
                subject=synset.id,
                predicate="hypernym",
                object=hypernym_id,
                source="wordnet",
                confidence=1.0,
                metadata=metadata.copy()
            )
            self.triples.append(triple)
        
        # Hyponym relations (inverse of hypernym)
        for hyponym_id in synset.hyponyms:
            triple = Triple(
                subject=synset.id,
                predicate="hyponym",
                object=hyponym_id,
                source="wordnet",
                confidence=1.0,
                metadata=metadata.copy()
            )
            self.triples.append(triple)
        
        # Meronym relations (PartOf)
        for meronym_id in synset.meronyms:
            triple = Triple(
                subject=synset.id,
                predicate="meronym",
                object=meronym_id,
                source="wordnet",
                confidence=1.0,
                metadata=metadata.copy()
            )
            self.triples.append(triple)
        
        # Holonym relations (HasPart)
        for holonym_id in synset.holonyms:
            triple = Triple(
                subject=synset.id,
                predicate="holonym",
                object=holonym_id,
                source="wordnet",
                confidence=1.0,
                metadata=metadata.copy()
            )
            self.triples.append(triple)
        
        # Similar relations
        for similar_id in synset.similar_to:
            triple = Triple(
                subject=synset.id,
                predicate="similar_to",
                object=similar_id,
                source="wordnet",
                confidence=0.9,  # Slightly lower confidence for similarity
                metadata=metadata.copy()
            )
            self.triples.append(triple)
        
        # Also see relations
        for related_id in synset.also_see:
            triple = Triple(
                subject=synset.id,
                predicate="also_see",
                object=related_id,
                source="wordnet",
                confidence=0.8,  # Lower confidence for "also see"
                metadata=metadata.copy()
            )
            self.triples.append(triple)
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert triples to pandas DataFrame.
        
        Returns:
            DataFrame with triple data
        """
        data = [triple.to_dict() for triple in self.triples]
        df = pd.DataFrame(data, columns=TRIPLE_COLUMNS)
        return df
    
    def save_triples(self, output_path: Path) -> None:
        """
        Save triples to TSV file.
        
        Args:
            output_path: Path to output TSV file
        """
        df = self.to_dataframe()
        df.to_csv(output_path, sep='\t', index=False, encoding='utf-8')
        print(f"✓ Saved {len(self.triples)} triples to {output_path}")
    
    def get_statistics(self) -> Dict[str, int]:
        """
        Get statistics about built triples.
        
        Returns:
            Dictionary with counts by predicate type
        """
        stats = {"total_triples": len(self.triples)}
        
        # Count by predicate
        predicate_counts = {}
        for triple in self.triples:
            pred = triple.predicate
            predicate_counts[pred] = predicate_counts.get(pred, 0) + 1
        
        stats["predicate_counts"] = predicate_counts
        
        # Count unique subjects and objects
        unique_subjects = set(t.subject for t in self.triples)
        unique_objects = set(t.object for t in self.triples)
        
        stats["unique_subjects"] = len(unique_subjects)
        stats["unique_objects"] = len(unique_objects)
        stats["unique_entities"] = len(unique_subjects | unique_objects)
        
        return stats


def build_triples_from_wordnet(output_path: Path) -> pd.DataFrame:
    """
    Convenience function to build triples from WordNet in one call.
    
    Args:
        output_path: Path to save output TSV file
    
    Returns:
        DataFrame containing all triples
    """
    # Load WordNet
    loader = WordNetLoader()
    loader.load_all_synsets()
    
    # Build triples
    builder = TripleBuilder(loader)
    builder.build_all_triples()
    
    # Save and return
    builder.save_triples(output_path)
    
    # Print statistics
    stats = builder.get_statistics()
    print("\nTriple Statistics:")
    print(f"  Total triples: {stats['total_triples']}")
    print(f"  Unique entities: {stats['unique_entities']}")
    print(f"  Unique subjects: {stats['unique_subjects']}")
    print(f"  Unique objects: {stats['unique_objects']}")
    print("\n  Predicate distribution:")
    for pred, count in stats['predicate_counts'].items():
        print(f"    {pred}: {count}")
    
    return builder.to_dataframe()


# ---------------------------------------------------------------------
# EXTENSION: FrameNet Triple Builder
# ---------------------------------------------------------------------

from .loaders.framenet_loader import FrameNetLoader, Frame
from .loaders.atomic_loader import AtomicLoader, AtomicEvent
from .loaders.conceptnet_loader import ConceptNetLoader, ConceptNetEdge

class FrameNetTripleBuilder:
    """Builds knowledge graph triples from FrameNet frames."""
    
    def __init__(self, framenet_loader: FrameNetLoader):
        """
        Initialize FrameNet triple builder.
        
        Args:
            framenet_loader: Loaded FrameNet data
        """
        self.loader = framenet_loader
        self.triples: List[Triple] = []
    
    def build_all_triples(self) -> List[Triple]:
        """
        Build triples from all loaded frames.
        
        Returns:
            List of Triple objects
        """
        print("Building triples from FrameNet frames...")
        
        frames = self.loader.frames
        total = len(frames)
        
        for idx, (frame_id, frame) in enumerate(frames.items()):
            if idx % 1000 == 0:
                print(f"  Processing {idx}/{total} frames...")
            
            self._build_frame_triples(frame)
        
        print(f"✓ Built {len(self.triples)} triples from FrameNet")
        return self.triples
    
    def _build_frame_triples(self, frame: Frame) -> None:
        """
        Build all triples for a single frame.
        
        Args:
            frame: Frame object
        """
        metadata = {
            "source": "framenet",
            "timestamp": datetime.utcnow().isoformat(),
            "frame_name": frame.name,
            "definition": frame.definition
        }
        
        # Frame Elements (Roles) -> HasRole
        for fe in frame.frame_elements:
             # Using "fn:FrameName.FE:RoleName"
             fe_id = f"{frame.id}.FE:{fe}"
             
             triple = Triple(
                subject=str(frame.id),
                predicate="HasRole",
                object=fe_id,
                source="framenet",
                confidence=1.0,
                metadata=metadata.copy()
             )
             self.triples.append(triple)
        
        # Lexical Units -> EvokedBy
        for lu in frame.lexical_units:
            lu_id = f"fn:LU:{lu}"
            
            triple = Triple(
                subject=str(frame.id),
                predicate="EvokedBy",
                object=lu_id,
                source="framenet",
                confidence=1.0,
                metadata=metadata.copy()
            )
            self.triples.append(triple)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert triples to pandas DataFrame."""
        data = [triple.to_dict() for triple in self.triples]
        df = pd.DataFrame(data, columns=TRIPLE_COLUMNS)
        return df
    
    def save_triples(self, output_path: Path) -> None:
        """Save triples to TSV file."""
        df = self.to_dataframe()
        df.to_csv(output_path, sep='\t', index=False, encoding='utf-8')
        print(f"✓ Saved {len(self.triples)} triples to {output_path}")


# ---------------------------------------------------------------------
# EXTENSION: ATOMIC Triple Builder
# ---------------------------------------------------------------------

class AtomicTripleBuilder:
    """Builds knowledge graph triples from ATOMIC events."""
    
    def __init__(self, atomic_loader: AtomicLoader):
        """
        Initialize ATOMIC triple builder.
        
        Args:
            atomic_loader: Loaded ATOMIC data
        """
        self.loader = atomic_loader
        self.triples: List[Triple] = []
    
    def build_all_triples(self) -> List[Triple]:
        """
        Build triples from all loaded events.
        
        Returns:
            List of Triple objects
        """
        print("Building triples from ATOMIC events...")
        
        events = self.loader.events
        total = len(events)
        
        for idx, event in enumerate(events):
            if idx % 10000 == 0:
                print(f"  Processing {idx}/{total} events...")
            
            self._build_event_triples(event)
        
        print(f"✓ Built {len(self.triples)} triples from ATOMIC")
        return self.triples
    
    def _build_event_triples(self, event: AtomicEvent) -> None:
        """
        Build triple for a single event.
        
        Args:
            event: AtomicEvent object
        """
        # We only build triples for relational events, not dummy node entries
        if event.category == "node":
            return
            
        metadata = {
            "source": "atomic",
            "timestamp": datetime.utcnow().isoformat(),
            "original_event": event.event,
            "target_text": event.target,
            "split": event.split
        }
        
        triple = Triple(
            subject=event.id,
            predicate=event.category, # e.g. xIntent
            object=event.object_id,
            source="atomic",
            confidence=1.0,
            metadata=metadata
        )
        self.triples.append(triple)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert triples to pandas DataFrame."""
        data = [triple.to_dict() for triple in self.triples]
        df = pd.DataFrame(data, columns=TRIPLE_COLUMNS)
        return df
    
    
    def save_triples(self, output_path: Path) -> None:
        """Save triples to TSV file."""
        df = self.to_dataframe()
        df.to_csv(output_path, sep='\t', index=False, encoding='utf-8')
        print(f"✓ Saved {len(self.triples)} triples to {output_path}")


# ---------------------------------------------------------------------
# EXTENSION: ConceptNet Triple Builder
# ---------------------------------------------------------------------

class ConceptNetTripleBuilder:
    """Builds knowledge graph triples from ConceptNet edges."""
    
    def __init__(self, conceptnet_loader: ConceptNetLoader):
        """
        Initialize ConceptNet triple builder.
        
        Args:
            conceptnet_loader: Loaded ConceptNet data loader (with file access)
        """
        self.loader = conceptnet_loader
        self.triples: List[Triple] = []
    
    def build_all_triples(self, limit: int = None) -> List[Triple]:
        """
        Build triples (streaming from loader).
        
        Args:
            limit: Optional limit/subset
            
        Returns:
            List of Triple objects
        """
        print("Building triples from ConceptNet (streaming)...")
        
        # Stream edges directly to triples to minimize memory usage
        # However, to be consistent with other builders, we often store them in self.triples list.
        # But ConceptNet is huge. 
        # For now, we'll append to list, but we should be careful. 
        # Ideally we'd stream write to file.
        # Given the previous memory optimization, we might handle it.
        # Or we can just use the limit for now, or assume we are filtering heavily.
        
        count = 0
        for edge in self.loader.load_english_edges(limit=limit):
            self._build_edge_triple(edge)
            count += 1
            if count % 100000 == 0:
                print(f"  Processed {count} edges into triples...")
                
        print(f"✓ Built {len(self.triples)} triples from ConceptNet")
        return self.triples
        
    def _build_edge_triple(self, edge: ConceptNetEdge) -> None:
        """Convert single edge to triple."""
        metadata = {
            "source": "conceptnet",
            "timestamp": datetime.utcnow().isoformat(),
            "dataset": edge.dataset,
            "surface_text": edge.surface_text,
            "weight": edge.weight
        }
        
        triple = Triple(
            subject=edge.subject_id, # e.g. /c/en/dog
            predicate=edge.relation, # e.g. /r/RelatedTo
            object=edge.object_id,   # e.g. /c/en/bark
            source="conceptnet",
            confidence=min(1.0, edge.weight / 2.0), # Normalize weight approx? default is 1.0
            metadata=metadata
        )
        self.triples.append(triple)
        
        # Add to nodes for Entity Resolution
        self.loader.nodes.add(edge.subject_id)
        self.loader.nodes.add(edge.object_id)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert triples to pandas DataFrame."""
        data = [triple.to_dict() for triple in self.triples]
        df = pd.DataFrame(data, columns=TRIPLE_COLUMNS)
        return df
    
    def save_triples(self, output_path: Path) -> None:
        """Save triples to TSV file."""
        df = self.to_dataframe()
        df.to_csv(output_path, sep='\t', index=False, encoding='utf-8')
        print(f"✓ Saved {len(self.triples)} triples to {output_path}")




if __name__ == "__main__":
    from .config import TRIPLES_WORDNET_FILE
    
    # Build triples
    df = build_triples_from_wordnet(TRIPLES_WORDNET_FILE)
    print(f"\nSample triples:")
    print(df.head(10))
