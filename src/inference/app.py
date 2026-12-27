"""
Streamlit Web UI for Interactive Real-Time Neuro-Symbolic Pipeline.
"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st
from PIL import Image, ImageDraw

# Add project root to sys path
BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.pipeline import perceive_image, trained_weights  # noqa: E402
from src.reasoning.qa_engine import QAEngine  # noqa: E402
from src.speech.stt import SpeechRecognitionError, transcribe  # noqa: E402
from src.speech.tts import speak  # noqa: E402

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
def draw_bboxes_on_image(image_path, triplets, image_id):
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
            
        if obj_lab != "scene" and obj_box and obj_box not in drawn_boxes:
            draw.rectangle(obj_box, outline="blue", width=3)
            draw.text((obj_box[0]+5, obj_box[1]+5), obj_lab, fill="blue")
            drawn_boxes.add(obj_box)
            
    return img


def process_image_pipeline(image_path: Path, variant: str = None):
    """Execute Scene Graph Extraction, Refinement, and Enrichment."""
    with st.spinner("⏳ Building, refining and enriching the scene graph..."):
        scene = perceive_image(Image.open(image_path), variant)
    for warning in scene["warnings"]:
        st.warning(warning)
    return (scene["enriched_sg_path"], scene["raw_triplets"],
            scene["refined_triplets"], scene["enriched_triplets"])

def main():
    st.title("🌌 Project Astrion: Neuro-Symbolic Agent")
    st.markdown("Upload an image, let the pipeline construct an **enriched semantic scene graph**, and ask questions via **speech**.")
    
    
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
        model_choice = st.radio(
            "Select YOLO Detection Weights",
            options=["After Augmentation (yolo26n/New)", "Before Augmentation (yolo26n/Old)"],
            index=0,
            horizontal=True
        )
        
        variant = "after" if model_choice.startswith("After") else "before"
        if not trained_weights(variant).exists():
            st.info("These weights are not on this machine, so the best available model is used.")
            variant = None

        uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png", "webp"])
        
        if uploaded_file is not None:
            # Save uploaded file to temp path
            temp_img_path = BASE_DIR / "src" / "scene-graph" / "results" / "uploaded_temp.jpg"
            temp_img_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_img_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            if st.session_state.uploaded_img_path != uploaded_file.file_id or st.session_state.last_weights != model_choice or st.button("Re-run Perception"):
                st.session_state.uploaded_img_path = uploaded_file.file_id
                st.session_state.last_weights = model_choice
                enr_sg_path, raw_trips, ref_trips, enr_trips = process_image_pipeline(temp_img_path, variant=variant)
                st.session_state.enriched_sg_path = enr_sg_path
                st.session_state.raw_triplets = raw_trips
                st.session_state.refined_triplets = ref_trips
                st.session_state.enriched_triplets = enr_trips
                st.success("Perception Pipeline Complete!")
            
            # Show image with bboxes
            if st.session_state.refined_triplets:
                visualized_img = draw_bboxes_on_image(
                    temp_img_path, st.session_state.refined_triplets, uploaded_file.file_id)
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
            
            typed = st.text_input("...or type it")

            question = None
            if typed:
                question = typed
            elif audio_data is not None:
                with st.spinner("Transcribing..."), NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    f.write(audio_data.getbuffer())
                try:
                    question = transcribe(f.name)
                    st.write(f"**Transcription:** \"{question}\"")
                except SpeechRecognitionError as error:
                    st.error(str(error))
                finally:
                    os.unlink(f.name)

            if question:
                with st.spinner("Reasoning..."):
                    engine = QAEngine(str(st.session_state.enriched_sg_path))
                    try:
                        result = engine.explain(question)
                    finally:
                        engine.close()
                st.success(f"**Answer:** {result.answer}")

                with st.expander("How was this answered?", expanded=True):
                    st.write(f"Method: {result.method}" + (f" ({result.note})" if result.note else ""))
                    if result.cypher:
                        st.code(result.cypher, language="cypher")
                        st.json(result.records)
                    for fact in result.facts:
                        st.markdown("- " + (fact.get("text")
                                            or f"{fact['subject']} **{fact['predicate']}** {fact['object']}"))

                with st.spinner("Generating Speech..."):
                    try:
                        with NamedTemporaryFile(suffix=".wav", delete=False) as f:
                            pass
                        speak(result.answer, f.name)
                        st.audio(Path(f.name).read_bytes(), format="audio/wav", autoplay=True)
                    except Exception as error:
                        st.warning(f"Speech is unavailable: {error}")
                    finally:
                        os.unlink(f.name)


if __name__ == "__main__":
    main()
