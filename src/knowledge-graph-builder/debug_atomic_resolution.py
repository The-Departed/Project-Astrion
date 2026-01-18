import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.loaders.atomic_loader import AtomicLoader
from src.entity_resolution import EntityResolver
import traceback

def debug_resolution():
    print("Initializing AtomicLoader...")
    loader = AtomicLoader(download_if_missing=False) # Should be downloaded already
    # Force load events if not lazy
    loader.load_all_events()
    print(f"Loaded {len(loader.events)} events.")
    print(f"Event map size: {len(loader.event_map)}")
    
    print("Initializing EntityResolver...")
    resolver = EntityResolver()
    resolver.register_atomic_loader(loader)
    
    print("Starting resolution...")
    try:
        nodes = resolver.resolve_entities()
        print(f"Resolution successful. Nodes: {len(nodes)}")
        
        # Test saving (mimic pipeline)
        output_path = Path("debug_nodes_canonicalized.tsv")
        print(f"Saving to {output_path}...")
        resolver.save_canonical_nodes(output_path)
        print("Save successful.")
        
    except Exception as e:
        print("ERROR IN RESOLUTION/SAVING:")
        traceback.print_exc()

if __name__ == "__main__":
    debug_resolution()
