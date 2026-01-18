"""
Setup script for Knowledge Graph Builder.
Verifies installation and downloads required data.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def check_dependencies():
    """Check if all required packages are installed."""
    print("Checking dependencies...")
    
    required_packages = [
        ('pandas', 'pandas'),
        ('numpy', 'numpy'),
        ('nltk', 'nltk'),
        ('sentence_transformers', 'sentence-transformers'),
        ('faiss', 'faiss-cpu'),
        ('networkx', 'networkx'),
        ('pyvis', 'pyvis'),
        ('matplotlib', 'matplotlib'),
    ]
    
    missing = []
    for module_name, package_name in required_packages:
        try:
            __import__(module_name)
            print(f"  ✓ {package_name}")
        except ImportError:
            print(f"  ✗ {package_name} - MISSING")
            missing.append(package_name)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✓ All dependencies installed")
    return True


def setup_directories():
    """Ensure all necessary directories exist."""
    print("\nSetting up directories...")
    
    from src.config import ensure_directories
    ensure_directories()
    
    print("✓ Directory structure ready")


def download_wordnet():
    """Download WordNet if not already present."""
    print("\nDownloading WordNet...")
    
    import nltk
    
    try:
        # Try to access WordNet
        from nltk.corpus import wordnet as wn
        wn.synsets('test')
        print("✓ WordNet already available")
    except LookupError:
        print("  Downloading WordNet corpus...")
        nltk.download('wordnet', quiet=False)
        nltk.download('omw-1.4', quiet=False)
        print("✓ WordNet downloaded")


def verify_setup():
    """Verify that setup is complete."""
    print("\nVerifying setup...")
    
    try:
        from src.wordnet_loader import WordNetLoader
        
        loader = WordNetLoader()
        print("✓ Can import WordNet loader")
        
        # Try to load a test synset
        from nltk.corpus import wordnet as wn
        synsets = wn.synsets('dog', pos='n')
        if synsets:
            print(f"✓ WordNet accessible (found {len(synsets)} synsets for 'dog')")
        
        print("\n" + "="*60)
        print("SETUP COMPLETE!")
        print("="*60)
        print("\nYou can now run the pipeline:")
        print("  python run_pipeline.py --verbose")
        print("\nOr explore with Jupyter:")
        print("  jupyter notebook notebooks/exploration.ipynb")
        
        return True
        
    except Exception as e:
        print(f"✗ Setup verification failed: {e}")
        return False


def main():
    """Main setup function."""
    print("="*60)
    print("Knowledge Graph Builder - Setup")
    print("="*60)
    print()
    
    # Check dependencies
    if not check_dependencies():
        print("\nPlease install missing dependencies and run setup again.")
        return False
    
    # Setup directories
    setup_directories()
    
    # Download WordNet
    download_wordnet()
    
    # Verify setup
    return verify_setup()


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
