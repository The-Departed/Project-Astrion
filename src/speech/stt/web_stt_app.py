from __future__ import annotations

import os
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request

try:
    from .inference import transcribe_audio
except ImportError:
    from inference import transcribe_audio

BASE_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

MODEL_PATH = BASE_DIR / "stt_model.pt"
MODEL_PATH = Path(os.getenv("STT_MODEL_PATH", str(MODEL_PATH)))


@app.get("/")
def index():
    return render_template("stt.html")


@app.post("/transcribe")
def transcribe_endpoint():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    audio_file = request.files["audio"]
    if not audio_file.filename:
        return jsonify({"error": "Empty filename"}), 400

    use_fallback = not MODEL_PATH.exists()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        audio_file.save(tmp_path)

    try:
        if use_fallback:
            import speech_recognition as sr
            recognizer = sr.Recognizer()
            with sr.AudioFile(str(tmp_path)) as source:
                audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
            return jsonify({"transcription": text, "fallback_used": True})
        else:
            text = transcribe_audio(tmp_path, MODEL_PATH)
            return jsonify({"transcription": text, "fallback_used": False})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
