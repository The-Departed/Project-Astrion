import os
import requests
import tarfile
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from ..config import PROCESSED_DATA_DIR

RAW_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "atomic"
ATOMIC_URL = "https://maartensap.com/atomic/data/atomic_data.tgz"

import hashlib

@dataclass
class AtomicEvent:
    id: str        # atomic:md5hash (Subject ID)
    event: str
    category: str  # e.g. xIntent, xEffect
    target: str    # The effect/intent text
    object_id: str # atomic:md5hash (Object ID)
    split: str     # train, dev, test

class AtomicLoader:
    def __init__(self, download_if_missing: bool = True):
        self.download_if_missing = download_if_missing
        self.events: List[AtomicEvent] = []
        self.event_map: Dict[str, AtomicEvent] = {}  # id -> event
        
        if download_if_missing:
            self._ensure_atomic_downloaded()
            
    def get_event(self, event_id: str) -> Optional[AtomicEvent]:
        """Get event by ID."""
        return self.event_map.get(event_id)
            
    def _ensure_atomic_downloaded(self) -> None:
        """Download and extract ATOMIC dataset if not present."""
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        
        # Check for expected CSV file (v4 is commonly used)
        expected_file = RAW_DATA_DIR / "v4_atomic_all_agg.csv"
        # The tgz might extract to a subdirectory, we'll need to check.
        # Let's assume we need to download if directory is basically empty.
        
        if expected_file.exists():
            return
            
        print(f"Downloading ATOMIC dataset from {ATOMIC_URL}...")
        try:
            tgz_path = RAW_DATA_DIR / "atomic_data.tgz"
            response = requests.get(ATOMIC_URL, stream=True)
            response.raise_for_status()
            
            with open(tgz_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print("Extracting ATOMIC dataset...")
            with tarfile.open(tgz_path, "r:gz") as tar:
                tar.extractall(path=RAW_DATA_DIR)
                
            print("✓ ATOMIC dataset ready.")
            
        except Exception as e:
            print(f"Error downloading/extracting ATOMIC: {e}")
            # Don't crash here, might be manually placed
    
    def load_all_events(self) -> List[AtomicEvent]:
        """Load all ATOMIC events from CSVs."""
        self.events = []
        
        # Look for the extracted file
        # The tgz typically contains 'atomic_data' folder or files directly.
        # We will look for v4_atomic_**.csv
        
        # Based on typical extraction: ./v4_atomic_all_agg.csv or ./atomic_data/v4_atomic_all_agg.csv
        candidates = list(RAW_DATA_DIR.rglob("v4_atomic_all_agg.csv"))
        if not candidates:
             candidates = list(RAW_DATA_DIR.rglob("v4_atomic_*.csv"))
        
        if not candidates:
            print("Warning: No ATOMIC CSV files found.")
            return []
            
        csv_path = candidates[0]
        print(f"Loading ATOMIC data from {csv_path}...")
        
        df = pd.read_csv(csv_path)
        
        # Columns: event, category (relation), target (completion), split, etc.
        # Expected cols: event, [relations like xIntent, xReAct...], split?
        # Actually v4_atomic_all_agg.csv usually has columns: 
        # event, xIntent, xNeed, xAttr, xEffect, xReact, xWant, oEffect, oReact, oWant, prefix, split
        
        # We need to iterate and flatten
        relations = ['xIntent', 'xNeed', 'xAttr', 'xEffect', 'xReact', 'xWant', 'oEffect', 'oReact', 'oWant']
        
        count = 0
        for _, row in df.iterrows():
            event_text = row.get('event', '')
            if not event_text:
                continue
                
            split = row.get('split', 'train')
            
            for rel in relations:
                if rel in row and pd.notna(row[rel]):
                    # Parse JSON-like list or string
                    targets = row[rel]
                    # It looks like '["text"]' or just text? 
                    # Usually in pandas read_csv it's a string representation of list '[]'
                    # We'll treat it as a string for now, but really we should parse it if it's a list.
                    # Let's inspect data first, but for now specific logic:
                    
                     # Assuming simple string for now, will refine after seeing data
                    targets_str = str(targets)
                    if targets_str.startswith('[') and targets_str.endswith(']'):
                         import ast
                         try:
                             target_list = ast.literal_eval(targets_str)
                         except:
                             target_list = [targets_str]
                    else:
                        target_list = [targets_str]
                        
                    for target in target_list:
                        if target and target != "none":
                            # Generate deterministic ID based on content
                            # prefix 'atomic' + hash of (event + category + target)
                            # Actually, we want nodes to be reusable.
                            # "PersonX pays bill" is a node. "to buy ticket" is a node.
                            # The Triple is Event -> Relation -> Target.
                            # So we need IDs for the Head (Event) and Tail (Target).
                            
                            # Head ID: atomic:hash(event_text)
                            head_hash = hashlib.md5(event_text.encode('utf-8')).hexdigest()[:12]
                            head_id = f"atomic:{head_hash}"
                            
                            # Tail ID: atomic:hash(target_text)
                            tail_hash = hashlib.md5(target.encode('utf-8')).hexdigest()[:12]
                            tail_id = f"atomic:{tail_hash}"
                            
                            # We store the relationship as an "Event" object here, 
                            # but really the AtomicEvent struct represents a Triple row.
                            # Let's verify what we need. 
                            # If we just store the triple info, that's fine.
                            # But for EntityResolution, we need to look up "atomic:head_id" -> "PersonX pays..."
                            
                            event_obj = AtomicEvent(
                                id=head_id, # This is the subject ID
                                event=event_text,
                                category=rel,
                                target=target,
                                object_id=tail_id, # This is the object ID
                                split=split
                            )
                            # We might have duplicates if we strictly map ID -> Object
                            # But here 'id' is just the subject ID. 
                            # We shouldn't map subject_ID -> Single AtomicEventRow, 
                            # because one subject has many categories.
                            
                            # For the loader's purpose of "Loading Data", returning a list of relations is fine.
                            # For "get_event(id)", we need to return the textual representation of that node.
                            
                            self.events.append(event_obj)
                            
                            # Store in map for lookups (preserving at least one instance for text lookup)
                            if head_id not in self.event_map:
                                self.event_map[head_id] = event_obj
                                
                            # Also map the target if we want to resolve it later
                            if tail_id not in self.event_map:
                                # Create a dummy event for the target so we can look up its text
                                self.event_map[tail_id] = AtomicEvent(
                                    id=tail_id,
                                    event=target, # Target becomes the main text for this node ID
                                    category="node",
                                    target="",
                                    object_id="", # No object for this node-only event
                                    split=split
                                )
                            
                            count += 1
                            
        print(f"Loaded {len(self.events)} ATOMIC entries.")
        print(f"Unique nodes indexed: {len(self.event_map)}")
        return self.events
