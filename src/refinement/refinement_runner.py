import sys
import os
# Force only PyTorch to avoid Keras 3 / TensorFlow initialization errors
os.environ["USE_TORCH"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" 
# Monkeypatch for older libraries using collections.Callable
import collections
if not hasattr(collections, 'Callable'):
    import collections.abc
    collections.Callable = collections.abc.Callable

import argparse
from pathlib import Path
from .refinement_config import INPUT_SCENE_GRAPH, OUTPUT_SCENE_GRAPH
from .refinement_loader import RefinementLoader
from .graph_refiner import GraphRefiner

def main():
    parser = argparse.ArgumentParser(description="Refine a raw scene graph using CSKG knowledge and spatial reasoning.")
    parser.add_argument("--input", type=str, default=str(INPUT_SCENE_GRAPH), help="Path to raw scene graph JSON")
    parser.add_argument("--output", type=str, default=str(OUTPUT_SCENE_GRAPH), help="Path to save refined scene graph")
    parser.add_argument("--no-kg", action="store_true", help="Disable Knowledge Graph validation")
    parser.add_argument("--verbose", action="store_true", help="Enable detailed logging")
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    print("=============================================================")
    print("SCENE GRAPH REFINEMENT MODULE")
    print("=============================================================")
    
    # 1. Load data
    loader = RefinementLoader(input_path)
    triplets = loader.load_triplets()
    
    if not triplets:
        print("No triplets to process in raw input. Proceeding with empty list.")

    # 2. Refine
    refiner = GraphRefiner(use_knowledge=not args.no_kg)
    try:
        refined_triplets, dropped_triplets = refiner.refine(triplets)
        
        # 3. Save
        loader.save_refined_graph(refined_triplets, output_path)
        
        # Log dropped
        if args.verbose and dropped_triplets:
            print("\nDropped Triplets Summary:")
            for tri in dropped_triplets:
                print(f"  - {tri.get('subject')} {tri.get('predicate')} {tri.get('object')} : {tri.get('reason')}")
                
    finally:
        refiner.shutdown()

    print("=============================================================")

if __name__ == "__main__":
    main()
