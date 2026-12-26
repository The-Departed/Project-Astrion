import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import logging
import re
import sys
import tempfile
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src import pipeline  # noqa: E402
from src.core.config import GEMINI_API_KEY  # noqa: E402
from src.reasoning.qa_engine import QAEngine  # noqa: E402
from src.speech.stt import SpeechRecognitionError, transcribe  # noqa: E402
from src.speech.tts import speak  # noqa: E402

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

AUDIO_DIR = pipeline.RESULTS_DIR / "audio"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
CORS(app)


def _variant():
    """The chosen weights if they exist, else None, which picks the best ones available."""
    choice = "before" if request.form.get("model_choice") == "before" else "after"
    return choice if pipeline.trained_weights(choice).exists() else None


def _failed(stage: str, error: Exception):
    LOGGER.exception("Error in %s", stage)
    return jsonify({"error": f"{stage} failed: {error}"}), 500


@app.route("/api/perceive", methods=["POST"])
def perceive():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    try:
        image = Image.open(request.files["image"].stream).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "The file is not a readable image"}), 400
    try:
        return jsonify(pipeline.perceive_image(image, _variant()))
    except Exception as error:
        return _failed("Perception", error)


@app.route("/api/perceive_video", methods=["POST"])
def perceive_video():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    video = request.files["video"]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{Path(video.filename or '').suffix or '.mp4'}"
        video.save(path)
        try:
            return jsonify(pipeline.perceive_video(str(path), _variant()))
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except Exception as error:
            return _failed("Video perception", error)


@app.route("/api/reason", methods=["POST"])
def reason():
    """Answers a spoken ("audio" file) or typed ("question" field) question about a scene."""
    try:
        graph = pipeline.scene_path(request.form.get("scene_id", ""))
    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 404
    except ValueError:
        return jsonify({"error": "scene_id is required"}), 400

    question = request.form.get("question", "").strip()
    if not question:
        if "audio" not in request.files:
            return jsonify({"error": "Send an audio file or a question"}), 400
        with tempfile.TemporaryDirectory() as folder:
            recording = Path(folder) / "recording"
            request.files["audio"].save(recording)
            try:
                question = transcribe(str(recording))
            except SpeechRecognitionError as error:
                return jsonify({"error": str(error)}), 422

    engine = None
    try:
        engine = QAEngine(str(graph))
        result = engine.explain(question)
    except Exception as error:
        return _failed("Reasoning", error)
    finally:
        if engine:
            engine.close()

    audio_url = None
    try:
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid4().hex}.wav"
        speak(result.answer, str(AUDIO_DIR / name))
        audio_url = f"/api/audio/{name}"
    except Exception:
        LOGGER.exception("Speech synthesis failed; returning the text answer only")

    return jsonify({"transcription": question, "audio_url": audio_url, **result.to_dict()})


@app.route("/api/audio/<name>", methods=["GET"])
def get_audio(name: str):
    path = AUDIO_DIR / name
    if not re.fullmatch(r"[0-9a-f]{32}\.wav", name) or not path.exists():
        return jsonify({"error": "Audio not found"}), 404
    return send_file(path, mimetype="audio/wav")


if __name__ == "__main__":
    if not GEMINI_API_KEY:
        LOGGER.warning("GEMINI_API_KEY is not set (see .env.example). Questions are answered by the "
                       "built-in symbolic reasoner only.")
    app.run(host="0.0.0.0", port=5000, debug=False)
