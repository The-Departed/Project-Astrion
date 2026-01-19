"""
CLI Runner for Scene Graph Enrichment.
"""

import sys
import collections
# Python 3.10+ compatibility fix
if not hasattr(collections, 'Callable'):
    import collections.abc
    collections.Callable = collections.abc.Callable

import argparse
from pathlib import Path
from .enrichment_config import INPUT_SCENE_GRAPH, OUTPUT_SCENE_GRAPH
from .enrichment_loader import EnrichmentLoader
from .graph_enricher import GraphEnricher

def main():
    parser = argparse.ArgumentParser(description="Enrich a refined scene graph with CSKG common-sense knowledge.")
    parser.add_argument("--input", type=str, default=str(INPUT_SCENE_GRAPH), help="Path to refined scene graph JSON")
    parser.add_argument("--output", type=str, default=str(OUTPUT_SCENE_GRAPH), help="Path to save enriched scene graph")
    parser.add_argument("--verbose", action="store_true", help="Detailed logging")
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    print("=============================================================")
    print("SCENE GRAPH ENRICHMENT MODULE")
    print("=============================================================")
    
    # 1. Load Refined Graph
    loader = EnrichmentLoader(input_path)
    triplets = loader.load_refined_graph()
    
    if not triplets:
        print("No triplets to enrich in refinement output. Proceeding with empty list.")
    
    # 2. Perform Enrichment
    enricher = GraphEnricher()
    try:
        enriched_triplets = enricher.enrich(triplets)
        
        # 3. Save Enriched Graph
        loader.save_enriched_graph(enriched_triplets, output_path)
        
        if args.verbose:
            inferred = [t for t in enriched_triplets if t.get("inferred")]
            print(f"\nSample Inferred Knowledge:")
            for item in inferred[:10]:
                print(f"  + ({item['subject']}) --[{item['predicate']}]--> ({item['object']})")
                
    except Exception as e:
        print(f"FAILED during enrichment: {e}")
        import traceback
        traceback.print_exc()
    finally:
        enricher.shutdown()

    print("=============================================================")

if __name__ == "__main__":
    main()
