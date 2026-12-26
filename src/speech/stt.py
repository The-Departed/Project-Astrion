"""Speech-to-text. Accepts any audio container ffmpeg can read, including browser WebM."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


class SpeechRecognitionError(RuntimeError):
    """The question could not be transcribed. The message is safe to show to the user."""


def _ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as error:
        raise SpeechRecognitionError("ffmpeg is not installed on the server.") from error


def to_wav(source: str, target: str) -> None:
    """Converts any audio file to the 16 kHz mono PCM WAV that speech_recognition needs."""
    done = subprocess.run(
        [_ffmpeg(), "-nostdin", "-y", "-loglevel", "error", "-i", str(source), "-vn",
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav", str(target)],
        capture_output=True, text=True, timeout=60)
    if done.returncode != 0:
        raise SpeechRecognitionError("The recording could not be read. Please record it again.")


def transcribe(audio_path: str) -> str:
    """Returns the spoken text, or raises SpeechRecognitionError. Never guesses a question."""
    try:
        import speech_recognition as sr
    except ImportError as error:
        raise SpeechRecognitionError("The SpeechRecognition package is not installed on the server.") from error

    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "question.wav"
        to_wav(audio_path, str(wav))
        recognizer = sr.Recognizer()
        with sr.AudioFile(str(wav)) as audio:
            data = recognizer.record(audio)
    try:
        return recognizer.recognize_google(data)
    except sr.UnknownValueError as error:
        raise SpeechRecognitionError("I couldn't understand the recording. Please try again.") from error
    except sr.RequestError as error:
        raise SpeechRecognitionError("The speech service could not be reached.") from error
