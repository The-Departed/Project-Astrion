
import csv
import gzip
import shutil
import requests
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Generator
import sys
from tqdm import tqdm

# Add src to path if needed (though usually handled by pipeline)
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import RAW_DATA_DIR

CONCEPTNET_URL = "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz"
CONCEPTNET_FILENAME = "conceptnet-assertions-5.7.0.csv.gz"

@dataclass
class ConceptNetEdge:
    """Represents a customized ConceptNet edge."""
    uri: str
    relation: str
    start_node: str
    end_node: str
    weight: float
    surface_text: Optional[str] = None
    dataset: Optional[str] = None
    
    # Custom IDs for our graph
    subject_id: str = field(init=False)
    object_id: str = field(init=False)

    def __post_init__(self):
        # Generate our internal IDs
        # ConceptNet URIs are like /c/en/example
        # We will use the full URI as the ID for now, or simplify
        self.subject_id = self.start_node
        self.object_id = self.end_node

class ConceptNetLoader:
    """Loader for ConceptNet 5.7 data."""
    
    def __init__(self, download_if_missing: bool = True):
        self.raw_dir = RAW_DATA_DIR / "conceptnet"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.raw_dir / CONCEPTNET_FILENAME
        
        if download_if_missing:
            self._ensure_downloaded()
            
        self.edges: List[ConceptNetEdge] = []
        self.nodes: set = set()
        
    def _ensure_downloaded(self) -> None:
        """Download ConceptNet if not present."""
        if not self.file_path.exists():
            print(f"Downloading ConceptNet from {CONCEPTNET_URL}...")
            response = requests.get(CONCEPTNET_URL, stream=True)
            total_size = int(response.headers.get('content-length', 0))
            
            with open(self.file_path, 'wb') as f, tqdm(
                desc="Downloading ConceptNet",
                total=total_size,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for data in response.iter_content(chunk_size=1024):
                    size = f.write(data)
                    bar.update(size)
            print("✓ Download complete.")
        else:
            print(f"ConceptNet data found at {self.file_path}")

    def load_english_edges(self, limit: int = None) -> Generator[ConceptNetEdge, None, None]:
        """
        Stream and load English-only edges from the ConceptNet CSV.
        
        Args:
            limit: Optional limit on number of edges to load (for testing)
        
        Yields:
            ConceptNetEdge objects
        """
        print(f"Reading ConceptNet data from {self.file_path}...")
        
        count = 0
        with gzip.open(self.file_path, 'rt', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            # Format: URI, Relation, Start, End, JSON info
            for row in tqdm(reader, desc="Processing ConceptNet"):
                if len(row) < 5:
                    continue
                    
                uri, relation, start, end, json_info = row
                
                # Filter for English
                # Start and End nodes usually look like /c/en/word
                if start.startswith("/c/en/") and end.startswith("/c/en/"):
                    
                    # Parse weight from JSON if possible, else default
                    # JSON string format in CSV: {"weight": 1.0, "dataset": "..."}
                    weight = 1.0
                    dataset = "unknown"
                    surface_text = None
                    
                    # Simple parsing to avoid json.loads overhead on millions of lines if possible?
                    # Or just use json.loads, it's safer.
                    import json
                    try:
                        meta = json.loads(json_info)
                        weight = meta.get('weight', 1.0)
                        dataset = meta.get('dataset', 'unknown')
                        surface_text = meta.get('surfaceText', None)
                    except:
                        pass
                    
                    edge = ConceptNetEdge(
                        uri=uri,
                        relation=relation,
                        start_node=start,
                        end_node=end,
                        weight=weight,
                        surface_text=surface_text,
                        dataset=dataset
                    )
                    
                    yield edge
                    count += 1
                    
                    if limit and count >= limit:
                        break
                        
        print(f"✓ Processed {count} ConceptNet edges.")

    def load_all_edges(self, limit: int = None) -> List[ConceptNetEdge]:
        """Load all edges into memory (WARNING: Huge memory usage)."""
        return list(self.load_english_edges(limit=limit))
