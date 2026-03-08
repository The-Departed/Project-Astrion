import os
import sys
import cv2
import json
import logging
import argparse
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

# Ensure scene-graph module path resolves specifically to its runner context
SG_DIR = BASE_DIR / "src" / "scene-graph" / "scene-graph-construction"
if str(SG_DIR) not in sys.path:
    sys.path.append(str(SG_DIR))

from scene_graph_runner import run_scene_graph
from src.refinement.refinement_loader import RefinementLoader
from src.refinement.graph_refiner import GraphRefiner
from src.enrichment.graph_enricher import GraphEnricher
from src.reasoning.qa_engine import QAEngine
from src.refinement.refinement_config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from src.speech.model import TTSModel

from src.video.frame_sampler import FrameSampler
from src.video.object_tracker import ObjectTracker
from src.video.temporal_graph_builder import TemporalGraphBuilder
from src.video.graph_memory import GraphMemory

LOGGER = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Real-time Video Reasoning Pipeline")
    parser.add_argument("--video", required=True, help="Path to video file or camera index (e.g. 0)")
    parser.add_argument("--query", type=str, default=None, help="Question to ask after processing")
    parser.add_argument("--max_frames", type=int, default=100, help="Max frames to process for the video before reasoning")
    return parser.parse_args()

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    
    # Initialize state
    frame_sampler = FrameSampler(sample_rate=5)
    tracker = ObjectTracker()
    temporal_builder = TemporalGraphBuilder()
    memory = GraphMemory(window_size=5) # Rolling temporal cache roughly ~ 25 frames
    
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        LOGGER.warning("GEMINI_API_KEY environment variable not set. Gemini API may fail.")
        
    cv_source = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(cv_source)
    
    sg_results_dir = BASE_DIR / "src" / "scene-graph" / "results"
    sg_results_dir.mkdir(parents=True, exist_ok=True)
    temp_img_path = sg_results_dir / "temp_video_frame.jpg"
    raw_sg_path = sg_results_dir / "raw_scene_graph.json"
    refined_sg_path = sg_results_dir / "refined_scene_graph.json"
    enriched_sg_path = sg_results_dir / "enriched_scene_graph.json"
    
    # Defaulting to best weights logic if exist
    weights_path = BASE_DIR / "src" / "scene-graph" / "yolo" / "yolo_results" / "yolo26n_after_augmentation" / "weights" / "best.pt"

    prev_enriched_graph = []

    try:
        while cap.isOpened() and frame_sampler.frame_count < args.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
                
            should_process = frame_sampler.should_process()
            if not should_process:
                continue
                
            LOGGER.info(f"Processing frame {frame_sampler.frame_count} for spatio-temporal dynamics.")
            cv2.imwrite(str(temp_img_path), frame)
            
            # --- 1. Scene Graph Construction ---
            run_scene_graph(
                inputs=[temp_img_path], 
                output_path=raw_sg_path, 
                weights_path=str(weights_path) if weights_path.exists() else None,
                score_threshold=0.2, 
                device="cpu"
            )
            
            # --- 2. Track Objects in Raw Graph ---
            if raw_sg_path.exists():
                with open(raw_sg_path, "r") as f:
                    raw_triplets = json.load(f)
                    
                tracked_triplets = tracker.track_graph(raw_triplets)
                
                with open(raw_sg_path, "w") as f:
                    json.dump(tracked_triplets, f, indent=4)
                    
            # --- 3. Refinement & Enrichment ---
            loader = RefinementLoader(raw_sg_path)
            triplets = loader.load_triplets()
            refiner = GraphRefiner()
            refined_triplets, _ = refiner.refine(triplets)
            loader.save_refined_graph(refined_triplets, refined_sg_path)
            
            enricher = GraphEnricher()
            enriched_triplets = enricher.enrich(refined_triplets)
            
            with open(enriched_sg_path, 'w', encoding='utf-8') as f:
                json.dump({"triplets": enriched_triplets, "version": "1.0_enriched_video"}, f, indent=4)
                
            # --- 4. Temporal Graph Building ---
            temporal_events = temporal_builder.build(prev_enriched_graph, enriched_triplets)
            prev_enriched_graph = enriched_triplets
            
            if temporal_events.get("event_candidates") or temporal_events.get("relation_transitions"):
                LOGGER.info(f"Temporal Activity: {temporal_events['event_candidates']} | {temporal_events['relation_transitions']}")
            
            # --- 5. Graph Memory Update ---
            graph_state = {
                "frame": frame_sampler.frame_count,
                "enriched_triplets": enriched_triplets,
                "temporal_events": temporal_events
            }
            memory.add_graph(graph_state)
            
    except Exception as e:
        LOGGER.error(f"Error executing video frame loops: {e}")
    finally:
        cap.release()
        
    if args.query and args.query.strip() != "":
        LOGGER.info(f"Initiating Interrogation over Graph Vector History -> '{args.query}'")
        temporal_context = memory.get_temporal_context_summary()
        context_string = ""
        
        if temporal_context:
            context_string = f"[TEMPORAL HISTORY]: Over the past several seconds, these events occurred sequentially: {', '.join(temporal_context)}. "
            LOGGER.info(f"Context Sent to Reasoner: {context_string}")

        qa_engine = QAEngine(str(enriched_sg_path), NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, api_key)
        
        enriched_question = f"{context_string} Using the temporal history provided and current Enriched Neo4j vector logic, strictly answer this question: {args.query}"
        
        LOGGER.info("Reasoning Engine computing logic matrix...")
        answer = qa_engine.answer(enriched_question)
        LOGGER.info(f"Synthesized Answer: {answer}")
        
        tts = TTSModel()
        temp_out_path = BASE_DIR / "src" / "video" / "response.wav"
        LOGGER.info("Synthesizing audio...")
        tts.synthesize(answer, str(temp_out_path))
        LOGGER.info(f"Audio fully flushed to {temp_out_path}")
    else:
        LOGGER.info("Video simulation complete. Run with --query to enact Neural Reasoner.")

if __name__ == "__main__":
    main()
