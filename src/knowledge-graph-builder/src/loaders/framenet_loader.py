"""
FrameNet Loader Module.
Downloads and extracts FrameNet data via NLTK.
"""

from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass
import nltk
from nltk.corpus import framenet as fn
from pathlib import Path
import json
import ssl

# Fix for NLTK download SSL issues
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

@dataclass
class Frame:
    """Represents a FrameNet frame."""
    id: int
    name: str
    definition: str
    lexical_units: List[str]
    frame_elements: List[str]  # Roles
    frame_relations: List[Dict] # inheritence, etc.

class FrameNetLoader:
    """Loads and processes FrameNet corpus data."""
    
    def __init__(self, download_if_missing: bool = True):
        self.download_if_missing = download_if_missing
        self.frames: Dict[str, Frame] = {}
        
        if download_if_missing:
            self._ensure_framenet_downloaded()
            
    def _ensure_framenet_downloaded(self) -> None:
        """Download FrameNet corpus if not already present."""
        try:
            fn.frames()[:1]
            print("✓ FrameNet corpus already available")
        except (LookupError, OSError):
            print("Downloading FrameNet corpus...")
            nltk.download('framenet_v17', quiet=False)
            print("✓ FrameNet corpus downloaded successfully")
            
    def load_all_frames(self) -> Dict[str, Frame]:
        """Load all FrameNet frames."""
        print("Loading FrameNet frames...")
        
        # fn.frames() returns a list of raw frame objects
        all_frames = fn.frames()
        total = len(all_frames)
        
        for idx, f in enumerate(all_frames):
            if idx % 200 == 0:
                print(f"  Processing frame {idx}/{total}...")
                
            frame_id = f"fn:{f.name}"
            
            # Extract basic info
            lu_names = [lu.name for lu in f.lexUnit.values()] if hasattr(f, 'lexUnit') else []
            fe_names = [fe.name for fe in f.FE.values()] if hasattr(f, 'FE') else []
            
            # Relations (Inheritance, Subframe, etc.)
            relations = []
            if hasattr(f, 'frameRelations'):
                 for rel in f.frameRelations:
                     # rel is a FrameRelation object
                     # We want relations where ANY frame is this frame, but usually we just store outgoing?
                     # FrameNet relations are directional.
                     # Let's just capture the type and the related frame.
                     # But traversing f.frameRelations might be slow if we do it for every frame.
                     # Actually fn.frames() objects contain relation info.
                     pass
                     
            # Create Frame object
            frame_obj = Frame(
                id=f.ID,
                name=f.name,
                definition=str(f.definition),
                lexical_units=lu_names,
                frame_elements=fe_names,
                frame_relations=[] # Populated later or on demand if resizing
            )
            
            self.frames[frame_id] = frame_obj
            
        print(f"✓ Loaded {len(self.frames)} frames from FrameNet")
        return self.frames

    def get_frame(self, frame_name: str) -> Optional[Frame]:
        return self.frames.get(f"fn:{frame_name}")
