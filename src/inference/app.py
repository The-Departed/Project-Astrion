"""
Streamlit Web UI for Interactive Real-Time Neuro-Symbolic Pipeline.
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st
from PIL import Image, ImageDraw

# Add project root to sys path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

# Scene Graph Construction
SG_DIR = BASE_DIR / "src" / "scene-graph" / "scene-graph-construction"
sys.path.append(str(SG_DIR))

# Import existing modules
from scene_graph_runner import run_scene_graph
from src.refinement.refinement_loader import RefinementLoader
from src.refinement.graph_refiner import GraphRefiner
from src.enrichment.graph_enricher import GraphEnricher
from src.speech.model import TTSModel
from src.reasoning.qa_engine import QAEngine

# Import local STT fallback
from src.inference.realtime_pipeline import run_stt

LOGGER = logging.getLogger(__name__)

st.set_page_config(
    page_title="Project Astrion",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a beautiful styling (optional Tailwind-like tokens can be simulated here via CSS)
st.markdown("""
    <style>
    .big-font { font-size: 24px !important; font-weight: 600; }
    .stAudio { margin-bottom: 2rem; }
    </style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def draw_bboxes_on_image(image_path, triplets):
    """Draw bounding boxes for all subjects and objects on the image."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    
    # We will just draw the subjects to avoid double-drawing too much
    # Or keep a set of drawn boxes to avoid overlapping identical labels
    drawn_boxes = set()
    
    for t in triplets:
        sub_lab, obj_lab = t.get("subject"), t.get("object")
        sub_box, obj_box = tuple(t.get("bbox_subject", [])), tuple(t.get("bbox_object", []))
        
        if sub_box and sub_box not in drawn_boxes:
            draw.rectangle(sub_box, outline="red", width=3)
            draw.text((sub_box[0]+5, sub_box[1]+5), sub_lab, fill="red")
            drawn_boxes.add(sub_box)
            
        if obj_box and obj_box not in drawn_boxes:
            draw.rectangle(obj_box, outline="blue", width=3)
            draw.text((obj_box[0]+5, obj_box[1]+5), obj_lab, fill="blue")
            drawn_boxes.add(obj_box)
            
    return img


def process_image_pipeline(image_path: Path, weights_path: str = None):
    """Execute Scene Graph Extraction, Refinement, and Enrichment."""
    sg_results_dir = BASE_DIR / "src" / "scene-graph" / "results"
    sg_results_dir.mkdir(parents=True, exist_ok=True)
    
    raw_sg_path = sg_results_dir / "raw_scene_graph.json"
    refined_sg_path = sg_results_dir / "refined_scene_graph.json"
    enriched_sg_path = sg_results_dir / "enriched_scene_graph.json"

    with st.spinner("⏳ Constructing Neural Scene Graph (YOLO + ViT)..."):
        run_scene_graph(inputs=[image_path], output_path=raw_sg_path, weights_path=weights_path, score_threshold=0.2, device="cpu")
        
    with st.spinner("⏳ Modulating Scene Graph Refinement..."):
        loader = RefinementLoader(raw_sg_path)
        triplets = loader.load_triplets()
        refiner = GraphRefiner()
        refined_triplets, _ = refiner.refine(triplets)
        loader.save_refined_graph(refined_triplets, refined_sg_path)
        
    with st.spinner("⏳ Triggering CSKG Contextual Enrichment..."):
        enricher = GraphEnricher()
        enriched_triplets = enricher.enrich(refined_triplets)
        with open(enriched_sg_path, 'w', encoding='utf-8') as f:
            json.dump({"triplets": enriched_triplets, "version": "1.0_enriched"}, f, indent=4)
            
    return enriched_sg_path, triplets, refined_triplets, enriched_triplets

def main():
    st.title("🌌 Project Astrion: Neuro-Symbolic Agent")
    st.markdown("Upload an image, let the pipeline construct an **enriched semantic scene graph**, and ask questions via **speech**.")
    
    # Secure API Key from user
    os.environ["GEMINI_API_KEY"] = "AIzaSyBPpePoBF6teyLDs9fKdp6NP_Wn7HSbWxM"
    
    # Initialization
    if "enriched_sg_path" not in st.session_state:
        st.session_state.enriched_sg_path = None
    if "raw_triplets" not in st.session_state:
        st.session_state.raw_triplets = []
    if "refined_triplets" not in st.session_state:
        st.session_state.refined_triplets = []
    if "enriched_triplets" not in st.session_state:
        st.session_state.enriched_triplets = []
    if "uploaded_img_path" not in st.session_state:
        st.session_state.uploaded_img_path = None
    if "last_weights" not in st.session_state:
        st.session_state.last_weights = None
        
    # --- UI Layout ---
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.subheader("1. Scene Perception")
        
        st.markdown("**Core Architecture Configuration**")
        weights_dir = BASE_DIR / "src" / "scene-graph" / "yolo" / "yolo_results"
        model_choice = st.radio(
            "Select YOLO Detection Weights",
            options=["After Augmentation (yolo26n/New)", "Before Augmentation (yolo26n/Old)"],
            index=0,
            horizontal=True
        )
        
        if model_choice == "After Augmentation (yolo26n/New)":
            selected_weights = str(weights_dir / "yolo26n_after_augmentation" / "weights" / "best.pt")
        else:
            selected_weights = str(weights_dir / "yolo26n_before_augmentation" / "weights" / "best.pt")

        uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png", "webp"])
        
        if uploaded_file is not None:
            # Save uploaded file to temp path
            temp_img_path = BASE_DIR / "src" / "scene-graph" / "results" / "uploaded_temp.jpg"
            temp_img_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_img_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            if st.session_state.uploaded_img_path != str(temp_img_path) or st.session_state.last_weights != selected_weights or st.button("Re-run Perception"):
                st.session_state.uploaded_img_path = str(temp_img_path)
                st.session_state.last_weights = selected_weights
                enr_sg_path, raw_trips, ref_trips, enr_trips = process_image_pipeline(temp_img_path, weights_path=selected_weights)
                st.session_state.enriched_sg_path = enr_sg_path
                st.session_state.raw_triplets = raw_trips
                st.session_state.refined_triplets = ref_trips
                st.session_state.enriched_triplets = enr_trips
                st.success("Perception Pipeline Complete!")
            
            # Show image with bboxes
            if st.session_state.refined_triplets:
                visualized_img = draw_bboxes_on_image(temp_img_path, st.session_state.refined_triplets)
                st.image(visualized_img, caption="Object Detections & Spatial Relations", use_container_width=True)
                
            # Expanders for detailed data
            with st.expander("Show Raw Scene Graph (Detected)"):
                st.dataframe(st.session_state.raw_triplets)
                
            with st.expander("Show Refined Scene Graph (Extracted)"):
                st.dataframe(st.session_state.refined_triplets)
                
            with st.expander("Show Enriched Scene Graph (Commonsense)"):
                st.dataframe(st.session_state.enriched_triplets)

    with col2:
        st.subheader("2. Interrogation & Reasoning")
        if not st.session_state.enriched_sg_path:
            st.info("Upload and process an image first to begin reasoning.")
        else:
            st.markdown("Record your question about the scene:")
            
            # Streamlit 1.39+ feature for capturing mic directly natively!
            audio_data = st.audio_input("Ask a question about the image")
            
            if audio_data is not None:
                with st.spinner("Transcribing..."):
                    # Save audio out
                    temp_audio_path = BASE_DIR / "src" / "inference" / "temp_input.wav"
                    with open(temp_audio_path, "wb") as f:
                        f.write(audio_data.getbuffer())
                    
                    question = run_stt(str(temp_audio_path))
                    st.write(f"**Transcription:** \"{question}\"")
                
                with st.spinner("Reasoning..."):
                    answer = None
                    api_key = os.environ.get("GEMINI_API_KEY", "")
                    from src.refinement.refinement_config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
                    qa_engine = QAEngine(
                        str(st.session_state.enriched_sg_path), 
                        NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, api_key
                    )
                    answer = qa_engine.answer(question)
                    st.success(f"**Answer:** {answer}")
                
                if answer:
                    with st.spinner("Generating Speech..."):
                        tts = TTSModel()
                        temp_out_path = BASE_DIR / "src" / "inference" / "response.wav"
                        tts.synthesize(answer, str(temp_out_path))
                        
                        st.markdown("**Agent Audio Response:**")
                        st.audio(str(temp_out_path), format="audio/wav", autoplay=True)


if __name__ == "__main__":
    main()
