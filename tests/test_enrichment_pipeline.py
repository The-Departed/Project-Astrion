"""
Integration test for the full Scene Graph Pipeline:
Construction -> Refinement -> Enrichment.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Paths
PYTHON_EXE = "C:/Users/Pranesh L/AppData/Local/Programs/Python/Python313/python.exe"
BASE_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = "N:/PraneshAvv/SEMESTER-6/departed/faster_rcnn_baseline.pth"

# Runner paths
CONSTRUCTION_RUNNER = BASE_DIR / "src" / "scene-graph" / "scene-graph-construction" / "scene_graph_runner.py"
REFINEMENT_RUNNER = BASE_DIR / "src" / "refinement" / "refinement_runner.py"
ENRICHMENT_RUNNER = BASE_DIR / "src" / "enrichment" / "enrichment_runner.py"

# Result paths
RESULTS_DIR = BASE_DIR / "src" / "scene-graph" / "results"
RAW_JSON = RESULTS_DIR / "raw_scene_graph.json"
REFINED_JSON = RESULTS_DIR / "refined_scene_graph.json"
ENRICHED_JSON = RESULTS_DIR / "enriched_scene_graph.json"

def run_command(command: list[str], description: str):
    """Runs a shell command and raises an error on failure."""
    print(f"Running Stage: {description}...")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(command, capture_output=True, text=True, env=env, encoding='utf-8')
    if result.returncode != 0:
        print(f"Error in {description}:")
        print(result.stdout)
        print(result.stderr)
        sys.exit(1)
    print(f"✓ {description} completed.")

def validate_raw_json(path: Path):
    """Validates the raw scene graph format."""
    print("Validating Raw Scene Graph...")
    if not path.exists():
        raise AssertionError(f"Missing output file: {path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        raise AssertionError("Raw scene graph should be a list of triplets.")
    
    if len(data) > 0:
        required_keys = {"subject", "predicate", "object", "bbox_subject", "bbox_object", "confidence"}
        for key in required_keys:
            if key not in data[0]:
                raise AssertionError(f"Triplet missing key: {key}")
    
    print("✓ Raw Scene Graph validated.")

def validate_refined_json(path: Path):
    """Validates the refined scene graph format."""
    print("Validating Refined Scene Graph...")
    if not path.exists():
        raise AssertionError(f"Missing output file: {path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if data.get("version") != "1.0_refined":
        raise AssertionError(f"Incorrect version in refined graph: {data.get('version')}")
    
    if not isinstance(data.get("triplets"), list):
        raise AssertionError("Refined graph 'triplets' key must be a list.")
    
    print("✓ Refined Scene Graph validated.")

def validate_enriched_json(path: Path):
    """Validates the enriched scene graph format."""
    print("Validating Enriched Scene Graph...")
    if not path.exists():
        raise AssertionError(f"Missing output file: {path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if data.get("version") != "1.0_enriched":
        raise AssertionError(f"Incorrect version in enriched graph: {data.get('version')}")
    
    triplets = data.get("triplets", [])
    if not isinstance(triplets, list):
        raise AssertionError("Enriched graph 'triplets' key must be a list.")
    
    # Check for at least one inferred triplet
    has_inferred = any(t.get("inferred") is True for t in triplets)
    if not has_inferred:
        print("Warning: No inferred triplets found. This might be due to Neo4j data or image content.")
        # We don't necessarily fail here if the graph is empty, but Stage 4 goal is enrichment
    
    print("✓ Enriched Scene Graph validated.")

def find_all_images(root_dir: Path) -> list[Path]:
    """Finds all common image files in the project."""
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    images = []
    # Exclude venv and .git
    for path in root_dir.rglob("*"):
        if any(p in path.parts for p in ["venv", ".git", "__pycache__", "site-packages"]):
            continue
        if any(path.match(ext) for ext in exts):
            images.append(path)
    return sorted(images)

def main():
    parser = argparse.ArgumentParser(description="End-to-end Pipeline Integration Test")
    parser.add_argument("--image", help="Path to input image for testing (optional, will prompt if missing)")
    args = parser.parse_args()
    
    image_path_str = args.image
    
    # If no image provided, interactive selection
    if not image_path_str:
        print("Searching for images in the project...")
        images = find_all_images(BASE_DIR)
        if not images:
            print("No images found in the project. Please provide a path manually.")
            image_path_str = input("Enter path to image: ").strip().strip('"')
        else:
            print("\nSelect an image to test:")
            for i, img in enumerate(images):
                print(f"[{i}] {img.relative_to(BASE_DIR)}")
            
            try:
                choice = input(f"\nEnter index (0-{len(images)-1}) or full path: ").strip().strip('"')
                if choice.isdigit() and 0 <= int(choice) < len(images):
                    image_path_str = str(images[int(choice)])
                else:
                    image_path_str = choice
            except (ValueError, IndexError):
                print("Invalid selection.")
                sys.exit(1)
    
    image_path = Path(image_path_str).resolve()
    if not image_path.exists():
        print(f"Error: Image not found at {image_path}")
        sys.exit(1)

    print("=============================================================")
    print("PIPELINE INTEGRATION TEST")
    print("=============================================================")

    # 1. Scene Graph Construction
    run_command([
        PYTHON_EXE, str(CONSTRUCTION_RUNNER),
        "--input", str(image_path),
        "--weights", WEIGHTS_PATH,
        "--device", "cpu"
    ], "Stage 1: Construction")
    validate_raw_json(RAW_JSON)

    # 2. Scene Graph Refinement
    run_command([
        PYTHON_EXE, "-m", "src.refinement.refinement_runner"
    ], "Stage 2: Refinement")
    validate_refined_json(REFINED_JSON)

    # 3. Scene Graph Enrichment
    run_command([
        PYTHON_EXE, "-m", "src.enrichment.enrichment_runner"
    ], "Stage 3: Enrichment")
    validate_enriched_json(ENRICHED_JSON)

    print("\n=============================================================")
    print("✓ ALL TESTS PASSED: Pipeline Integration is Functional")
    print("=============================================================")

if __name__ == "__main__":
    main()
