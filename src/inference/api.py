import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from dotenv import load_dotenv
load_dotenv()

gemini_key = os.getenv("GEMINI_API_KEY")
if gemini_key:
    os.environ["GEMINI_API_KEY"] = gemini_key

import sys
import json
import logging
from pathlib import Path

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

# Add Scene Graph Construction to path
SG_DIR = BASE_DIR / "src" / "scene-graph" / "scene-graph-construction"
sys.path.append(str(SG_DIR))

from scene_graph_runner import run_scene_graph
from src.refinement.refinement_loader import RefinementLoader
from src.refinement.graph_refiner import GraphRefiner
from src.enrichment.graph_enricher import GraphEnricher
from src.speech.model import TTSModel
from src.reasoning.qa_engine import QAEngine
from src.inference.realtime_pipeline import run_stt
from src.refinement.refinement_config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

import cv2
from src.video.frame_sampler import FrameSampler
from src.video.object_tracker import ObjectTracker
from src.video.temporal_graph_builder import TemporalGraphBuilder
from src.video.graph_memory import GraphMemory

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

def process_image_pipeline(image_path: Path, weights_path: str = None):
    sg_results_dir = BASE_DIR / "src" / "scene-graph" / "results"
    sg_results_dir.mkdir(parents=True, exist_ok=True)
    
    raw_sg_path = sg_results_dir / "raw_scene_graph.json"
    refined_sg_path = sg_results_dir / "refined_scene_graph.json"
    enriched_sg_path = sg_results_dir / "enriched_scene_graph.json"

    run_scene_graph(inputs=[image_path], output_path=raw_sg_path, weights_path=weights_path, score_threshold=0.2, device="cpu")
        
    loader = RefinementLoader(raw_sg_path)
    triplets = loader.load_triplets()
    refiner = GraphRefiner()
    refined_triplets, _ = refiner.refine(triplets)
    loader.save_refined_graph(refined_triplets, refined_sg_path)
        
    enricher = GraphEnricher()
    enriched_triplets = enricher.enrich(refined_triplets)
    with open(enriched_sg_path, 'w', encoding='utf-8') as f:
        json.dump({"triplets": enriched_triplets, "version": "1.0_enriched"}, f, indent=4)
            
    return str(enriched_sg_path), triplets, refined_triplets, enriched_triplets

@app.route("/api/perceive", methods=["POST"])
def perceive():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400
        
    image_file = request.files["image"]
    model_choice = request.form.get("model_choice", "after")
    
    weights_dir = BASE_DIR / "src" / "scene-graph" / "yolo" / "yolo_results"
    if model_choice == "after":
        selected_weights = str(weights_dir / "yolo26n_after_augmentation" / "weights" / "best.pt")
    else:
        selected_weights = str(weights_dir / "yolo26n_before_augmentation" / "weights" / "best.pt")

    temp_img_path = BASE_DIR / "src" / "scene-graph" / "results" / "uploaded_temp.jpg"
    temp_img_path.parent.mkdir(parents=True, exist_ok=True)
    image_file.save(temp_img_path)
    
    try:
        enr_sg_path, raw_trips, ref_trips, enr_trips = process_image_pipeline(temp_img_path, weights_path=selected_weights)
        return jsonify({
            "enriched_sg_path": enr_sg_path,
            "raw_triplets": raw_trips,
            "refined_triplets": ref_trips,
            "enriched_triplets": enr_trips
        })
    except Exception as e:
        LOGGER.error(f"Error in pipeline: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/perceive_video", methods=["POST"])
def perceive_video():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400
        
    video_file = request.files["video"]
    model_choice = request.form.get("model_choice", "after")
    
    weights_dir = BASE_DIR / "src" / "scene-graph" / "yolo" / "yolo_results"
    selected_weights = str(weights_dir / "yolo26n_after_augmentation" / "weights" / "best.pt")
    if model_choice != "after":
        selected_weights = str(weights_dir / "yolo26n_before_augmentation" / "weights" / "best.pt")

    temp_video_path = BASE_DIR / "src" / "scene-graph" / "results" / "uploaded_temp.mp4"
    video_file.save(temp_video_path)
    
    try:
        frame_sampler = FrameSampler(sample_rate=5)
        tracker = ObjectTracker()
        temporal_builder = TemporalGraphBuilder()
        memory = GraphMemory(window_size=5)
        
        cap = cv2.VideoCapture(str(temp_video_path))
        
        sg_results_dir = BASE_DIR / "src" / "scene-graph" / "results"
        temp_img_path = sg_results_dir / "temp_video_frame.jpg"
        raw_sg_path = sg_results_dir / "raw_scene_graph.json"
        refined_sg_path = sg_results_dir / "refined_scene_graph.json"
        enriched_sg_path = sg_results_dir / "enriched_scene_graph.json"
        
        prev_enriched_graph = []
        max_frames_to_read = 30 # Limit for API responsiveness
        
        while cap.isOpened() and frame_sampler.frame_count < max_frames_to_read:
            ret, frame = cap.read()
            if not ret:
                break
            
            should_process = frame_sampler.should_process()
            if not should_process:
                continue
                
            cv2.imwrite(str(temp_img_path), frame)
            
            run_scene_graph(inputs=[temp_img_path], output_path=raw_sg_path, weights_path=selected_weights, score_threshold=0.2, device="cpu")
            
            if raw_sg_path.exists():
                with open(raw_sg_path, "r") as f:
                    raw_triplets = json.load(f)
                tracked_triplets = tracker.track_graph(raw_triplets)
                with open(raw_sg_path, "w") as f:
                    json.dump(tracked_triplets, f, indent=4)
                    
            loader = RefinementLoader(raw_sg_path)
            triplets = loader.load_triplets()
            refiner = GraphRefiner()
            refined_triplets, _ = refiner.refine(triplets)
            loader.save_refined_graph(refined_triplets, refined_sg_path)
            
            enricher = GraphEnricher()
            enriched_triplets = enricher.enrich(refined_triplets)
            
            with open(enriched_sg_path, 'w', encoding='utf-8') as f:
                json.dump({"triplets": enriched_triplets, "version": "1.0_enriched_video"}, f, indent=4)
                
            temporal_events = temporal_builder.build(prev_enriched_graph, enriched_triplets)
            prev_enriched_graph = enriched_triplets
            
            graph_state = {
                "frame": frame_sampler.frame_count,
                "enriched_triplets": enriched_triplets,
                "temporal_events": temporal_events
            }
            memory.add_graph(graph_state)
            
        cap.release()
        
        temporal_context = memory.get_temporal_context_summary()
        context_string = ""
        if temporal_context:
            context_string = f"Over the past several seconds, these events occurred sequentially: {', '.join(temporal_context)}."
            
        return jsonify({
            "enriched_sg_path": str(enriched_sg_path),
            "raw_triplets": raw_triplets,
            "refined_triplets": refined_triplets,
            "enriched_triplets": enriched_triplets,
            "temporal_context": context_string
        })
    except Exception as e:
        LOGGER.error(f"Error in video pipeline: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/reason", methods=["POST"])
def reason():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
        
    audio_file = request.files["audio"]
    enriched_sg_path = request.form.get("enriched_sg_path")
    temporal_context = request.form.get("temporal_context", "")
    
    if not enriched_sg_path:
        return jsonify({"error": "enriched_sg_path is required"}), 400

    temp_audio_path = BASE_DIR / "src" / "inference" / "temp_input.wav"
    audio_file.save(temp_audio_path)
    
    try:
        question = run_stt(str(temp_audio_path))
        
        if temporal_context:
            enriched_question = f"[TEMPORAL HISTORY]: {temporal_context} Using the temporal history provided and current Enriched Neo4j vector logic, strictly answer this question: {question}"
        else:
            enriched_question = question
            
        api_key = os.environ.get("GEMINI_API_KEY", "")
        qa_engine = QAEngine(
            enriched_sg_path, 
            NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, api_key
        )
        answer = qa_engine.answer(enriched_question)
        
        tts = TTSModel()
        temp_out_path = BASE_DIR / "src" / "inference" / "response.wav"
        tts.synthesize(answer, str(temp_out_path))
        
        return jsonify({
            "transcription": question,
            "answer": answer,
            "audio_url": "/api/audio/response.wav"
        })
    except Exception as e:
        LOGGER.error(f"Error in reasoning: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/audio/response.wav", methods=["GET"])
def get_audio():
    temp_out_path = BASE_DIR / "src" / "inference" / "response.wav"
    if temp_out_path.exists():
        return send_file(temp_out_path, mimetype="audio/wav")
    return jsonify({"error": "Audio not found"}), 404

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
