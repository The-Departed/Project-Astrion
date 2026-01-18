import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.loaders.atomic_loader import AtomicLoader

def test_loader():
    print("Initializing AtomicLoader...")
    loader = AtomicLoader(download_if_missing=True)
    
    print("Loading events...")
    events = loader.load_all_events()
    
    if events:
        print(f"\nSuccessfully loaded {len(events)} events.")
        print("Sample events:")
        for i, event in enumerate(events[:5]):
            print(f"{i+1}. {event}")
    else:
        print("No events loaded.")

if __name__ == "__main__":
    test_loader()
