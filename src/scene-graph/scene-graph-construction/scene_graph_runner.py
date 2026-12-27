"""Entrypoint for scene graph construction: YOLO detections -> pairwise relations -> triplets."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import List

from PIL import Image
import torch

# Ensure local imports work regardless of current working directory
CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from detector import Detection, YoloDetector
from graph_builder import Triplet, build_triplets, isolated_triplets, save_triplets
from relation_infer import RelationPredictor

LOGGER = logging.getLogger(__name__)


def _gather_images(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    images: List[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(path.glob(ext))
        images.extend(path.glob(ext.upper()))
    return sorted(images)


def number_duplicates(detections: List[Detection]) -> List[Detection]:
    """Gives repeated classes distinct names (person_1, person_2) so nodes do not merge."""
    totals = Counter(d.label for d in detections)
    seen: Counter = Counter()
    named = []
    for d in detections:
        seen[d.label] += 1
        name = f"{d.label}_{seen[d.label]}" if totals[d.label] > 1 else d.label
        named.append(replace(d, label=name))
    return named


class SceneGraphBuilder:
    """Holds the loaded models, so many images or frames share one set of weights."""

    def __init__(self, weights_path: str | None = None, score_threshold: float = 0.2,
                 device: str | None = None, relation_checkpoint: str | None = None) -> None:
        compute_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.detector = YoloDetector(weights_path=weights_path, score_threshold=score_threshold,
                                     device=str(compute_device))
        self.relations = RelationPredictor(compute_device, relation_checkpoint)

    def detect(self, image: Image.Image) -> List[Detection]:
        return self.detector.predict(image)

    def relate(self, image: Image.Image, detections: List[Detection]) -> List[Triplet]:
        if len(detections) < 2:
            return isolated_triplets(detections)
        return build_triplets(detections, self.relations.predict_relations(image, detections))

    def build(self, image: Image.Image) -> List[Triplet]:
        return self.relate(image, number_duplicates(self.detect(image)))


def run_scene_graph(
    inputs: List[Path],
    output_path: Path,
    weights_path: str | None = None,
    score_threshold: float = 0.2,
    device: str | None = None,
) -> None:
    builder = SceneGraphBuilder(weights_path, score_threshold, device)
    triplets: List[Triplet] = []
    for image_path in inputs:
        LOGGER.info(f"Processing image: {image_path}")
        triplets.extend(builder.build(Image.open(image_path).convert("RGB")))
    save_triplets(triplets, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Neural Scene graph construction runner")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to image file or directory of images",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to YOLO trained weights. If omitted, searches dynamically.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.2,
        help="Detection confidence threshold",
    )
    parser.add_argument(
        "--output",
        default=str(
            Path(__file__).resolve().parents[1]
            / "results"
            / "raw_scene_graph.json"
        ),
        help="Output JSON path for raw scene graph triplets",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run inference on (e.g. 'cpu', 'cuda')",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    
    input_path = Path(args.input).resolve()
    images = _gather_images(input_path)
    if not images:
        raise FileNotFoundError(f"No images found at {input_path}")
        
    output_path = Path(args.output).resolve()
    
    run_scene_graph(
        inputs=images,
        output_path=output_path,
        weights_path=args.weights,
        score_threshold=args.score_threshold,
        device=args.device,
    )
    LOGGER.info(f"Raw scene graph written to {output_path}")


if __name__ == "__main__":
    main()
