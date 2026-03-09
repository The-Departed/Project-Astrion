import streamlit as st
import tempfile
from tempfile import NamedTemporaryFile
import subprocess
import platform
import wave
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
import speech_recognition as sr
import io

matplotlib.use("Agg")

def run_stt(audio_path: str) -> str:
    """
    Fallback STT implementation using python's speech_recognition.
    Since existing TTS logic triggers pyttsx3 fallback or Coqui, 
    we implement a pure python fallback here for raw STT parsing.
    """
    try:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            # using google web STT as an offline fallback/simple API wrapper replacement 
            text = recognizer.recognize_google(audio_data)
            return text
    except ImportError:
        print("SpeechRecognition library not installed. Falling back to default transcribed text.")
        return "What is the cat sitting on?"
    except Exception as e:
        print(f"STT Error: {e}. Falling back to default transcribed text.")
        return "What is the cat sitting on?"


BASE_DIR = Path(__file__).resolve().parent


# ── Audio utils ─────────────────────────────────────────────────────────────

def read_wav_numpy(path: Path):
    with wave.open(str(path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    fmt = {1: np.int8, 2: np.int16, 4: np.int32}.get(sampwidth, np.int16)
    data = np.frombuffer(raw, dtype=fmt).astype(np.float32)
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    data /= float(np.iinfo(fmt).max)
    return data, sample_rate


# ── Mel spectrogram (pure numpy) ────────────────────────────────────────────

def compute_mel_spectrogram(data: np.ndarray, sample_rate: int,
                             n_fft: int = 1024, hop_length: int = 256,
                             n_mels: int = 80) -> np.ndarray:
    window = np.hanning(n_fft)
    n_frames = max(1, 1 + (len(data) - n_fft) // hop_length)
    stft = np.zeros((n_fft // 2 + 1, n_frames), dtype=np.float32)
    for i in range(n_frames):
        frame = data[i * hop_length: i * hop_length + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        fft = np.fft.rfft(frame * window, n=n_fft)
        stft[:, i] = np.abs(fft)

    fmin, fmax = 0.0, sample_rate / 2.0
    mel_min = 2595 * np.log10(1 + fmin / 700)
    mel_max = 2595 * np.log10(1 + fmax / 700)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    bin_pts = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    filterbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        lo, mid, hi = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
        if mid > lo:
            filterbank[m - 1, lo:mid] = (np.arange(lo, mid) - lo) / (mid - lo)
        if hi > mid:
            filterbank[m - 1, mid:hi] = (hi - np.arange(mid, hi)) / (hi - mid)

    mel = np.dot(filterbank, stft)
    return np.log(np.clip(mel, 1e-5, None))


def plot_mel(log_mel: np.ndarray, title: str) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(9, 3), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    img = ax.imshow(log_mel, aspect="auto", origin="lower", cmap="magma")
    ax.set_title(title, color="white", fontsize=11, pad=6)
    ax.set_xlabel("Time frames", color="#aaa", fontsize=9)
    ax.set_ylabel("Mel bins", color="#aaa", fontsize=9)
    ax.tick_params(colors="#aaa")
    for s in ax.spines.values():
        s.set_edgecolor("#333")
    plt.colorbar(img, ax=ax).ax.yaxis.set_tick_params(labelcolor="white")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#0e1117")
    plt.close(fig)
    buf.seek(0)
    return buf


# ── TTS (Windows SAPI female → pyttsx3) ────────────────────────────────────

def handle_tts(text: str):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_path = Path(tmp.name)
    try:
        if platform.system().lower() == "windows":
            safe_out = str(out_path).replace("'", "''")
            safe_text = text.replace("'", "''")
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Volume = 100; $s.Rate = 0; "
                "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Gender -eq 'Female' }; "
                "if ($v) { $s.SelectVoice($v[0].VoiceInfo.Name) }; "
                f"$s.SetOutputToWaveFile('{safe_out}'); "
                f"$s.Speak('{safe_text}'); $s.Dispose();"
            )
            r = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                capture_output=True, text=True)
            if not (r.returncode == 0 and out_path.exists()):
                raise RuntimeError("SAPI failed")
        else:
            import pyttsx3
            engine = pyttsx3.init()
            for v in engine.getProperty("voices"):
                if any(n in v.name.lower() for n in ("female", "zira", "hazel")):
                    engine.setProperty("voice", v.id)
                    break
            engine.setProperty("rate", 170)
            engine.save_to_file(text, str(out_path))
            engine.runAndWait()

        # Normalize volume
        data, sr_rate = read_wav_numpy(out_path)
        rms = float(np.sqrt(np.mean(data ** 2)))
        if rms > 1e-6:
            data = np.clip(data * (0.2 / rms), -1.0, 1.0)
        pcm16 = (data * 32767).astype(np.int16)
        import scipy.io.wavfile as wf
        wf.write(str(out_path), sr_rate, np.stack([pcm16, pcm16], axis=1))

        audio_bytes = out_path.read_bytes()
        mel = compute_mel_spectrogram(data, sr_rate)
        return audio_bytes, mel, sr_rate

    except Exception as e:
        st.error(f"TTS failed ({type(e).__name__}): {e}")
        return None, None, None
    finally:
        if out_path.exists():
            out_path.unlink(missing_ok=True)


# ── STT (pydub converts any browser format → clean WAV → Google API) ────────

def run_stt(audio_path: str) -> str:
    """
    Transcribe audio using Google Web Speech API.
    Mirrors src/inference/realtime_pipeline.py::run_stt from the reference codebase.
    Falls back to a placeholder string on any failure so the pipeline never crashes.
    """
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        return ""          # Google heard nothing intelligible
    except sr.RequestError:
        return ""          # No internet / API error
    except Exception:
        return ""


def handle_stt(audio_bytes: bytes):
    """Save Streamlit audio bytes to disk and call run_stt, matching the reference pipeline."""
    with NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = Path(tmp.name)

    transcription = ""
    mel = None
    sr_rate = 16000

    try:
        # Mel spectrogram (best effort — non-blocking)
        try:
            data, sr_rate = read_wav_numpy(tmp_path)
            st.caption(f"📊 WAV ok — sr={sr_rate} Hz | "
                       f"frames={len(data)} | "
                       f"mean_amp={np.abs(data).mean():.5f}")
            mel = compute_mel_spectrogram(data, sr_rate)
        except Exception as ex:
            st.caption(f"⚠️ Could not read as WAV: {ex}  |  header={audio_bytes[:4].hex().upper()}")

        # Transcribe using the same pattern as the reference realtime_pipeline.py
        transcription = run_stt(str(tmp_path))

        if not transcription:
            st.warning("⚠️ Could not understand audio — speak clearly and try again.")

    except Exception as e:
        st.error(f"STT error ({type(e).__name__}): {e}")
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return transcription, mel, sr_rate


# ── UI ──────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Project Astrion Speech Hub", page_icon="🎙️", layout="centered")
st.title("🎙️ Project Astrion Speech Hub")
st.markdown("Fast and unified interface for **Speech-to-Text** and **Text-to-Speech** generation.")

mode = st.radio("Select Mode:", ("Speech-to-Text (STT)", "Text-to-Speech (TTS)"), horizontal=True)
st.divider()

if mode == "Speech-to-Text (STT)":
    st.header("🎤 Speech-to-Text")
    st.write("Record your voice, then click **Transcribe Audio**.")

    audio_value = st.audio_input("Record audio here")

    if audio_value is not None:
        with st.spinner("Transcribing..."):
            # Exact pattern from reference realtime_pipeline:
            # save audio_data.getbuffer() to disk, then call run_stt(path)
            with NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(audio_value.getbuffer())
                tmp_path = Path(tmp.name)

            transcription = run_stt(str(tmp_path))

            # Mel spectrogram (best effort)
            mel, sr_rate = None, 16000
            try:
                data, sr_rate = read_wav_numpy(tmp_path)
                mel = compute_mel_spectrogram(data, sr_rate)
            except Exception:
                pass
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

        st.write(f"**Transcription:** \"{transcription}\"")

        if not transcription:
            st.warning("⚠️ Could not understand audio — please speak clearly and try again.")

        if mel is not None:
            st.subheader("🎼 Mel Spectrogram")
            st.image(plot_mel(mel, f"Input Audio — Mel Spectrogram (sr={sr_rate} Hz)"),
                     use_container_width=True)

        if transcription:
            st.balloons()

elif mode == "Text-to-Speech (TTS)":
    st.header("🔊 Text-to-Speech")
    st.write("Enter text and click **Generate Audio**.")

    text_input = st.text_area("Input Text:", height=100, placeholder="Type something here...")

    if st.button("Generate Audio", type="primary"):
        if not text_input.strip():
            st.error("Please enter some text.")
        else:
            with st.spinner("Synthesizing..."):
                audio_bytes, mel, sr_rate = handle_tts(text_input)

            if mel is not None:
                st.subheader("🎼 Mel Spectrogram")
                st.image(plot_mel(mel, f"Generated Audio — Mel Spectrogram (sr={sr_rate} Hz)"),
                         use_container_width=True)

            if audio_bytes:
                st.subheader("🎵 Generated Audio")
                st.audio(audio_bytes, format="audio/wav")
                st.success("Done!")
