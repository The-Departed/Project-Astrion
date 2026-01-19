"""
Loader for raw scene graph triplets.
"""

import json
from typing import List, Dict, Any
from pathlib import Path
from .refinement_config import INPUT_SCENE_GRAPH

class RefinementLoader:
    """
    Loads raw scene graph data for refinement.
    """
    
    def __init__(self, file_path: Path = INPUT_SCENE_GRAPH):
        self.file_path = file_path

    def load_triplets(self) -> List[Dict[str, Any]]:
        """
        Loads raw triplets from a JSON file.
        Each triplet should have: subject, predicate, object, bbox_subject, bbox_object, confidence.
        """
        if not self.file_path.exists():
            print(f"Warning: Input file {self.file_path} not found. Returning empty list.")
            return []
            
        try:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Handle both list of triplets or nested dictionary if present
            if isinstance(data, dict) and "triplets" in data:
                return data["triplets"]
            elif isinstance(data, list):
                return data
            else:
                print("Error: Unknown scene graph JSON format.")
                return []
        except Exception as e:
            print(f"Error loading triplets: {e}")
            return []

    def save_refined_graph(self, 
                          refined_triplets: List[Dict[str, Any]], 
                          output_path: Path) -> None:
        """
        Saves the refined scene graph to a JSON file.
        """
        output_data = {
            "version": "1.0_refined",
            "triplets": refined_triplets
        }
        
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=4, ensure_ascii=False)
            print(f"✓ Refined scene graph saved to {output_path}")
        except Exception as e:
            print(f"Error saving refined graph: {e}")
