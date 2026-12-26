"""
The perception pipeline shared by the API, the Streamlit app and the command-line tools:
detect -> (track) -> relate -> refine -> enrich -> save.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
SG_DIR = BASE_DIR / "src" / "scene-graph" / "scene-graph-construction"
for _path in (str(BASE_DIR), str(SG_DIR)):
    if _path not in sys.path:
        sys.path.append(_path)

from detector import trained_weights  # noqa: E402
from scene_graph_runner import SceneGraphBuilder  # noqa: E402
from src.core.cskg_client import CSKGClient  # noqa: E402
from src.enrichment.graph_enricher import GraphEnricher  # noqa: E402
from src.refinement.graph_refiner import GraphRefiner  # noqa: E402
from src.video.frame_sampler import sample_video  # noqa: E402
from src.video.graph_memory import GraphMemory  # noqa: E402
from src.video.object_tracker import ObjectTracker  # noqa: E402
from src.video.temporal_graph_builder import TemporalGraphBuilder  # noqa: E402

LOGGER = logging.getLogger(__name__)

RESULTS_DIR = BASE_DIR / "src" / "scene-graph" / "results"
SCENES_DIR = RESULTS_DIR / "scenes"
MAX_VIDEO_FRAMES = 16


@lru_cache(maxsize=2)
def get_builder(variant: Optional[str] = None) -> SceneGraphBuilder:
    """Loads the models once per weights variant ("after", "before", or None for the best available)."""
    return SceneGraphBuilder(weights_path=str(trained_weights(variant)) if variant else None)


def scene_path(scene_id: str) -> Path:
    """Path of a saved scene. Only accepts ids made by this module, never a path."""
    if not re.fullmatch(r"[0-9a-f]{32}", scene_id or ""):
        raise ValueError("Invalid scene id")
    path = SCENES_DIR / f"{scene_id}.json"
    if not path.exists():
        raise FileNotFoundError("This scene no longer exists. Run the perception step again.")
    return path


def _save(raw, refined, enriched, events) -> str:
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    scene_id = uuid.uuid4().hex
    (SCENES_DIR / f"{scene_id}.json").write_text(json.dumps({
        "version": "2.0_enriched", "raw_triplets": raw, "refined_triplets": refined,
        "triplets": enriched, "events": events}, indent=2, ensure_ascii=False), encoding="utf-8")
    return scene_id


def _result(raw, refined, dropped, enriched, events, builder, client) -> Dict[str, Any]:
    scene_id = _save(raw, refined, enriched, events)
    warnings = []
    if not client.connected:
        warnings.append("Neo4j is not reachable, so no commonsense knowledge was added.")
    return {
        "scene_id": scene_id,
        "enriched_sg_path": str(SCENES_DIR / f"{scene_id}.json"),
        "raw_triplets": raw, "refined_triplets": refined, "dropped_triplets": dropped,
        "enriched_triplets": enriched, "events": events,
        "relation_mode": builder.relations.mode, "warnings": warnings,
    }


def perceive_image(image: Image.Image, variant: Optional[str] = None,
                   builder: Optional[SceneGraphBuilder] = None,
                   client: Optional[CSKGClient] = None) -> Dict[str, Any]:
    builder = builder or get_builder(variant)
    owned, client = client is None, client or CSKGClient()
    try:
        raw = [t.to_dict() for t in builder.build(image.convert("RGB"))]
        refined, dropped = GraphRefiner(client=client).refine(raw)
        enriched = GraphEnricher(client).enrich(refined)
        return _result(raw, refined, dropped, enriched, [], builder, client)
    finally:
        if owned:
            client.close()


def perceive_frames(frames: Iterable[Tuple[float, Image.Image]], variant: Optional[str] = None,
                    builder: Optional[SceneGraphBuilder] = None,
                    client: Optional[CSKGClient] = None) -> Dict[str, Any]:
    """Builds one graph and a timeline from (time in seconds, image) pairs."""
    from dataclasses import replace

    builder = builder or get_builder(variant)
    owned, client = client is None, client or CSKGClient()
    raw_memory, memory, tracker = GraphMemory(), GraphMemory(), ObjectTracker()
    temporal, previous, dropped = None, [], []
    try:
        refiner = GraphRefiner(client=client)
        for time_s, image in frames:
            image = image.convert("RGB")
            if temporal is None:  # movement counts from 4% of the frame diagonal
                temporal = TemporalGraphBuilder(0.04 * (image.width ** 2 + image.height ** 2) ** 0.5)
            detections = builder.detect(image)
            names = tracker.update([(d.label, d.bbox) for d in detections])
            detections = [replace(d, label=name) for d, name in zip(detections, names)]
            raw = [t.to_dict() for t in builder.relate(image, detections)]
            refined, rejected = refiner.refine(raw)
            events = temporal.build(previous, refined, time_s, first=not memory.graphs)
            raw_memory.add_graph(raw, [], time_s)
            memory.add_graph(refined, events, time_s)
            dropped.extend(rejected)
            previous = refined
        if not memory.graphs:
            raise ValueError("The video contains no readable frames.")
        merged = memory.merged_triplets()
        enriched = GraphEnricher(client).enrich(merged)
        result = _result(raw_memory.merged_triplets(), merged, dropped, enriched, memory.events(), builder, client)
        result["temporal_context"] = "\n".join(memory.get_temporal_context_summary())
        result["frames_processed"] = len(memory.graphs)
        return result
    finally:
        if owned:
            client.close()


def perceive_video(path: str, variant: Optional[str] = None, max_frames: int = MAX_VIDEO_FRAMES,
                   **kwargs) -> Dict[str, Any]:
    frames = ((time_s, Image.fromarray(frame[:, :, ::-1]))
              for _, time_s, frame in sample_video(path, max_samples=max_frames))
    return perceive_frames(frames, variant, **kwargs)
