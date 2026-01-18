"""
Test script to validate Knowledge Graph Builder installation.
"""

import sys
from pathlib import Path
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def test_imports():
    """Test that all modules can be imported."""
    print("Testing module imports...")
    
    modules = [
        'src.config',
        'src.wordnet_loader',
        'src.triple_builder',
        'src.normalizer',
        'src.predicate_mapper',
        'src.entity_resolution',
        'src.enricher',
        'src.embedder',
        'src.indexer',
        'src.provenance',
        'src.exporter',
        'src.visualizer'
    ]
    
    for module in modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except Exception as e:
            print(f"  ✗ {module}: {e}")
            return False
    
    print("✓ All modules imported successfully\n")
    return True


def test_wordnet_loader():
    """Test WordNet loading functionality."""
    print("Testing WordNet loader...")
    
    try:
        from src.wordnet_loader import WordNetLoader
        
        loader = WordNetLoader()
        
        # Test search
        results = loader.search_synsets("computer", pos="n")
        
        if results:
            print(f"  ✓ Found {len(results)} synsets for 'computer'")
            print(f"    Example: {results[0].id} - {results[0].definition[:50]}...")
            return True
        else:
            print("  ✗ No results found")
            return False
            
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_normalizer():
    """Test text normalization."""
    print("\nTesting normalizer...")
    
    try:
        from src.normalizer import TextNormalizer
        
        normalizer = TextNormalizer()
        
        test_cases = [
            ("Dog-Breed", "dog breed"),
            ("THE_QUICK_FOX", "the quick fox"),
            ("Canis_Familiaris", "canis familiaris")
        ]
        
        for input_text, expected in test_cases:
            result = normalizer.normalize_entity_name(input_text)
            if result == expected:
                print(f"  ✓ '{input_text}' -> '{result}'")
            else:
                print(f"  ✗ '{input_text}' -> '{result}' (expected '{expected}')")
                return False
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_predicate_mapper():
    """Test predicate mapping."""
    print("\nTesting predicate mapper...")
    
    try:
        from src.predicate_mapper import PredicateMapper
        
        mapper = PredicateMapper()
        
        test_cases = [
            ("hypernym", "IsA"),
            ("meronym", "PartOf"),
            ("holonym", "HasPart")
        ]
        
        for source, expected in test_cases:
            result = mapper.map_predicate(source)
            if result == expected:
                print(f"  ✓ '{source}' -> '{result}'")
            else:
                print(f"  ✗ '{source}' -> '{result}' (expected '{expected}')")
                return False
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_embedder():
    """Test embedding generation (without downloading full model)."""
    print("\nTesting embedder (quick check)...")
    
    try:
        from src.embedder import NodeEmbedder
        
        print("  Note: Full model download may take time on first run")
        print("  Creating embedder instance...")
        
        # This will trigger model download if needed
        embedder = NodeEmbedder()
        
        # Test embedding a simple text
        text = "This is a test"
        embedding = embedder.embed_text(text)
        
        if embedding is not None and len(embedding) > 0:
            print(f"  ✓ Generated embedding with dimension: {len(embedding)}")
            return True
        else:
            print("  ✗ Failed to generate embedding")
            return False
            
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_mini_pipeline():
    """Run a mini version of the pipeline with limited data."""
    print("\nTesting mini pipeline...")
    
    try:
        from src.wordnet_loader import WordNetLoader
        from src.triple_builder import TripleBuilder
        
        # Load a small sample
        loader = WordNetLoader()
        
        # Just test with a few synsets
        test_synsets = loader.search_synsets("dog", pos="n")[:5]
        
        if not test_synsets:
            print("  ✗ Could not load test synsets")
            return False
        
        print(f"  ✓ Loaded {len(test_synsets)} test synsets")
        
        # Test triple building on small sample
        from src.triple_builder import Triple
        
        test_synset = test_synsets[0]
        if test_synset.hypernyms:
            triple = Triple(
                subject=test_synset.id,
                predicate="hypernym",
                object=test_synset.hypernyms[0],
                source="wordnet",
                confidence=1.0,
                metadata={"test": True}
            )
            print(f"  ✓ Created test triple: {triple.subject} -> {triple.predicate} -> {triple.object}")
            return True
        else:
            print("  ⚠ Test synset has no hypernyms, but structure is valid")
            return True
            
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("Knowledge Graph Builder - Test Suite")
    print("="*60)
    print()
    
    tests = [
        ("Module Imports", test_imports),
        ("WordNet Loader", test_wordnet_loader),
        ("Text Normalizer", test_normalizer),
        ("Predicate Mapper", test_predicate_mapper),
        ("Embedder", test_embedder),
        ("Mini Pipeline", test_mini_pipeline),
    ]
    
    results = []
    start_time = time.time()
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))
        
        print()
    
    elapsed = time.time() - start_time
    
    # Summary
    print("="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8} - {test_name}")
    
    print()
    print(f"Results: {passed}/{total} tests passed")
    print(f"Time: {elapsed:.2f} seconds")
    
    if passed == total:
        print("\n✓ ALL TESTS PASSED")
        print("\nYou can now run the full pipeline:")
        print("  python run_pipeline.py --verbose")
        return True
    else:
        print(f"\n✗ {total - passed} TEST(S) FAILED")
        print("\nPlease check the errors above and ensure:")
        print("  1. All dependencies are installed (pip install -r requirements.txt)")
        print("  2. WordNet is downloaded (python setup.py)")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
