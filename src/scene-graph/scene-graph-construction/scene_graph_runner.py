"""Entrypoint for scene graph construction stage.
Loads Faster R-CNN detections, infers pairwise spatial relations,
builds triplets, and saves them to raw_scene_graph.json.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

# Ensure local imports work regardless of current working directory
CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from detector import FasterRCNNDetector
from graph_builder import build_triplets, save_triplets

LOGGER = logging.getLogger(__name__)


def _gather_images(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    images: List[Path] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(path.glob(ext))
        images.extend(path.glob(ext.upper()))
    return sorted(images)


# run_scene_graph function removed; logic moved to main to support multiple detectors



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scene graph construction runner")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to image file or directory of images",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to Faster R-CNN trained weights (.pth).",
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
        "--detector",
        type=str,
        default="faster-rcnn",
        choices=["faster-rcnn", "yolo"],
        help="Detector type to use: 'faster-rcnn' or 'yolo'",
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
    
    # Import locally to avoid circular dependency issues if any
    from detector import FasterRCNNDetector, YOLODetector
    
    if args.detector == "yolo":
        LOGGER.info("Using YOLO Detector")
        # For YOLO, weights_path can be None (uses default) or a path
        detector = YOLODetector(weights_path=args.weights, score_threshold=args.score_threshold, device=args.device)
    else:
        LOGGER.info("Using Faster R-CNN Detector")
        detector = FasterRCNNDetector(weights_path=args.weights, score_threshold=args.score_threshold, device=args.device)

    all_triplets = []
    for image_path in images:
        detections = detector.predict(str(image_path), score_threshold=args.score_threshold)
        triplets = build_triplets(detections)
        all_triplets.extend(triplets)
    save_triplets(all_triplets, output_path)
    LOGGER.info("Raw scene graph written to %s", output_path)


if __name__ == "__main__":
    main()
