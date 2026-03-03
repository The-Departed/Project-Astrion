from flask import Flask, render_template, request, send_from_directory
from pathlib import Path
from datetime import datetime
import threading
import platform
import subprocess
import uuid

app = Flask(__name__)

OUTPUT_DIR = Path("outputs/web_tts").absolute()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_tts_lock = threading.Lock()


def _pick_voice_by_gender_pyttsx3(engine, gender: str):
    voices = engine.getProperty("voices") or []
    if not voices:
        return None

    female_hints = ["female", "woman", "zira", "hazel", "susan", "aria", "jenny"]
    male_hints = ["male", "man", "david", "mark", "george", "guy"]
    hints = female_hints if gender == "female" else male_hints

    for voice in voices:
        text_blob = f"{getattr(voice, 'id', '')} {getattr(voice, 'name', '')}".lower()
        if any(h in text_blob for h in hints):
            return voice.id

    return voices[0].id


def _sapi_to_file(text: str, out_path: Path, gender: str):
    text_escaped = text.replace("'", "''")

    if gender == "female":
        preferred = ["Zira", "Jenny", "Aria", "Hazel", "Female"]
    else:
        preferred = ["David", "Mark", "George", "Guy", "Male"]

    preferred_filter = " -or ".join([f"$_.VoiceInfo.Name -match '{p}'" for p in preferred])

    ps_script = f"""
Add-Type -AssemblyName System.Speech;
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer;
$voices = $synth.GetInstalledVoices();
$match = $voices | Where-Object {{ {preferred_filter} }} | Select-Object -First 1;
if ($match -ne $null) {{ $synth.SelectVoice($match.VoiceInfo.Name); }}
$synth.Volume = 100;
$synth.Rate = 0;
$synth.SetOutputToWaveFile('{str(out_path).replace("'", "''")}');
$synth.Speak('{text_escaped}');
$synth.Dispose();
"""

    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        check=True,
        capture_output=True,
        text=True,
    )


def _pyttsx3_to_file(text: str, out_path: Path, gender: str):
    import pyttsx3

    engine = pyttsx3.init()
    voice_id = _pick_voice_by_gender_pyttsx3(engine, gender)
    if voice_id:
        engine.setProperty("voice", voice_id)
    engine.setProperty("rate", 170)
    engine.setProperty("volume", 1.0)
    engine.save_to_file(text, str(out_path))
    engine.runAndWait()


def generate_speech(text: str, gender: str, out_path: Path):
    with _tts_lock:
        if platform.system().lower() == "windows":
            try:
                _sapi_to_file(text, out_path, gender)
                return
            except Exception:
                pass

        _pyttsx3_to_file(text, out_path, gender)


@app.get("/")
def index():
    return render_template("tts_index.html")


@app.post("/synthesize")
def synthesize():
    text = (request.form.get("text") or "").strip()
    gender = (request.form.get("gender") or "female").strip().lower()

    if gender not in {"male", "female"}:
        gender = "female"

    if not text:
        return render_template("tts_index.html", error="Please enter text.")

    filename = f"speech_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.wav"
    out_path = OUTPUT_DIR / filename

    try:
        generate_speech(text, gender, out_path)
    except Exception as exc:
        return render_template("tts_index.html", error=f"Failed to generate speech: {exc}")

    return render_template(
        "tts_index.html",
        success="Speech generated successfully.",
        audio_file=filename,
        selected_gender=gender,
        input_text=text,
    )


@app.get("/audio/<path:filename>")
def serve_audio(filename: str):
    return send_from_directory(str(OUTPUT_DIR), filename, as_attachment=False)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
