"""
Loader and Saver for Scene Graph Enrichment.
"""

import json
from typing import List, Dict, Any
from pathlib import Path
from .enrichment_config import INPUT_SCENE_GRAPH, OUTPUT_SCENE_GRAPH

class EnrichmentLoader:
    """
    Handles file I/O for the enrichment stage.
    """
    
    def __init__(self, input_path: Path = INPUT_SCENE_GRAPH):
        self.input_path = input_path

    def load_refined_graph(self) -> List[Dict[str, Any]]:
        """
        Loads the output from the refinement stage.
        """
        if not self.input_path.exists():
            print(f"Error: Refined scene graph not found at {self.input_path}")
            return []
            
        try:
            with open(self.input_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract triplets list from standard format
            if isinstance(data, dict) and "triplets" in data:
                return data["triplets"]
            return []
        except Exception as e:
            print(f"Error loading refined graph: {e}")
            return []

    def save_enriched_graph(self, 
                           enriched_triplets: List[Dict[str, Any]], 
                           output_path: Path = OUTPUT_SCENE_GRAPH) -> None:
        """
        Saves the final scene graph with inferred relations.
        """
        output_data = {
            "version": "1.0_enriched",
            "triplets": enriched_triplets
        }
        
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=4, ensure_ascii=False)
            print(f"✓ Enriched scene graph saved to {output_path}")
        except Exception as e:
            print(f"Error saving enriched graph: {e}")
