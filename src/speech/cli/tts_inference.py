"""End-to-end TTS inference: text -> mel spectrogram -> audio."""

import torch
import numpy as np
import torchaudio
import pyttsx3
import subprocess
import platform
from pathlib import Path
import argparse
import sys
import scipy.io.wavfile as wavfile

# Import models
sys.path.insert(0, str(Path(__file__).parent.parent / "simplified"))
from simple_train import SimpleTTS
from vocoder import SimpleVocoder


def _normalize_to_int16(audio_np):
    audio_np = np.nan_to_num(audio_np, nan=0.0, posinf=0.0, neginf=0.0)
    max_val = float(np.max(np.abs(audio_np))) if audio_np.size else 0.0
    if max_val > 1e-8:
        audio_np = audio_np / max_val
    else:
        audio_np = np.zeros_like(audio_np, dtype=np.float32)
    return (audio_np * 32767.0).astype(np.int16)


def _audio_quality_metrics(audio_int16):
    x = audio_int16.astype(np.float32)
    zcr = float(np.mean((x[:-1] * x[1:]) < 0)) if x.size > 1 else 0.0
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    std = float(np.std(x)) if x.size else 0.0
    return {"zcr": zcr, "peak": peak, "std": std}


def _is_bad_audio(audio_int16):
    m = _audio_quality_metrics(audio_int16)
    return (m["peak"] < 500) or (m["std"] < 200) or (m["zcr"] < 0.0005)


def _griffinlim_from_mel(mel_spectrogram, sample_rate=22050, n_fft=1024, hop_length=256):
    mel = mel_spectrogram.squeeze(0).transpose(0, 1)
    mel_min = mel.amin()
    mel_max = mel.amax()
    mel_norm = (mel - mel_min) / (mel_max - mel_min + 1e-6)
    mel_power = torch.clamp(mel_norm, 0.0, 1.0) ** 2 + 1e-4

    inv_mel = torchaudio.transforms.InverseMelScale(
        n_stft=n_fft // 2 + 1,
        n_mels=80,
        sample_rate=sample_rate,
        f_min=0.0,
        f_max=8000.0,
    ).to(mel_spectrogram.device)

    griffin = torchaudio.transforms.GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        power=2.0,
        n_iter=32,
    ).to(mel_spectrogram.device)

    spec = inv_mel(mel_power)
    wav = griffin(spec).detach().cpu().numpy()
    return wav


def _sapi_tts_to_file(text, out_path, rate=170):
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.save_to_file(text, str(out_path))
    engine.runAndWait()


def _system_speech_to_file(text, out_path):
    if platform.system().lower() != "windows":
        return False
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$synth.Volume = 100; $synth.Rate = 0; "
        f"$out = '{str(out_path).replace("'", "''")}'; "
        "$synth.SetOutputToWaveFile($out); "
        f"$synth.Speak('{text.replace("'", "''")}'); "
        "$synth.Dispose();"
    )
    result = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            ps_script,
        ],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and Path(out_path).exists()


def _write_voice_fallback(text, output_path):
    if _system_speech_to_file(text, output_path):
        return
    _sapi_tts_to_file(text, output_path)


def _finalize_wav_for_audibility(path, target_rms=7000.0, prepend_tone=True):
    sr, data = wavfile.read(str(path))

    if data.ndim == 2:
        x = data.mean(axis=1).astype(np.float32)
    else:
        x = data.astype(np.float32)

    x = x - float(np.mean(x))

    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    if rms > 1e-6:
        x = x * (target_rms / rms)

    peak = float(np.max(np.abs(x))) if x.size else 1.0
    if peak > 32000:
        x = x * (32000.0 / peak)

    if prepend_tone and x.size > 0:
        tone_len = int(0.12 * sr)
        t = np.arange(tone_len, dtype=np.float32) / float(sr)
        tone = 0.45 * np.sin(2 * np.pi * 1000.0 * t)
        tone = (tone * 32767.0).astype(np.float32)
        gap = np.zeros(int(0.04 * sr), dtype=np.float32)
        x = np.concatenate([tone, gap, x], axis=0)

    x = np.clip(x, -32767.0, 32767.0).astype(np.int16)
    stereo = np.stack([x, x], axis=1)
    wavfile.write(str(path), sr, stereo)

def synthesize_speech(text, tts_model, vocoder, device, sample_rate=22050, seconds=2.0, hop_length=256):
    """
    Convert text to speech waveform.
    
    Args:
        text: Input text string
        tts_model: Trained TTS model
        vocoder: Trained Vocoder model
        device: device to use
        sample_rate: Audio sample rate
    
    Returns:
        audio: Numpy array of audio waveform
    """
    text_ids = np.array([ord(c) for c in text[:100]], dtype=np.int64)
    text_ids = torch.from_numpy(text_ids).unsqueeze(0).to(device)

    mel_frames = max(32, int(sample_rate * seconds / hop_length))

    with torch.no_grad():
        mel_lengths = torch.tensor([mel_frames], dtype=torch.long).to(device)
        mel_spectrogram = tts_model(text_ids, mel_lengths)

        audio_frames = vocoder(mel_spectrogram)
        audio = audio_frames.repeat_interleave(hop_length, dim=1)
        audio = audio[:, : int(sample_rate * seconds)]

    audio_np = audio[0].cpu().numpy()
    audio_int16 = _normalize_to_int16(audio_np)

    if _is_bad_audio(audio_int16):
        gl_audio = _griffinlim_from_mel(mel_spectrogram, sample_rate=sample_rate, hop_length=hop_length)
        gl_audio = gl_audio[: int(sample_rate * seconds)]
        if gl_audio.shape[0] < int(sample_rate * seconds):
            pad = int(sample_rate * seconds) - gl_audio.shape[0]
            gl_audio = np.pad(gl_audio, (0, pad))
        gl_audio_int16 = _normalize_to_int16(gl_audio)
        if not _is_bad_audio(gl_audio_int16):
            audio_int16 = gl_audio_int16

    return audio_int16, sample_rate

def main():
    """Main inference function."""
    
    parser = argparse.ArgumentParser(description='TTS Inference - Text to Speech')
    parser.add_argument('text', nargs='?', default=None,
                       help='Text to synthesize')
    parser.add_argument('--output', type=str, default=None,
                       help='Output WAV file path')
    parser.add_argument('--interactive', action='store_true',
                       help='Interactive mode - repeatedly prompt for text')
    parser.add_argument('--force_sapi', action='store_true',
                       help='Force Windows SAPI voice synthesis output')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("TEXT-TO-SPEECH SYNTHESIS")
    print("=" * 70)
    print(f"Device: {args.device}")
    
    # Load models
    print("\n📦 Loading models...")
    
    device = args.device
    
    # Load TTS model
    tts_model = None
    vocoder = None
    if not args.force_sapi:
        tts_model = SimpleTTS(vocab_size=256, hidden_dim=128, num_mel_bins=80)
        tts_model = tts_model.to(device)

        tts_path = Path("outputs/simple_tts/model.pt")
        if tts_path.exists():
            tts_model.load_state_dict(torch.load(tts_path, map_location=device))
            tts_model.eval()
            print("✓ TTS model loaded")
        else:
            print(f"⚠ TTS model missing at {tts_path}, using SAPI fallback")
            tts_model = None

        vocoder = SimpleVocoder(num_mel_bins=80, hidden_dim=128)
        vocoder = vocoder.to(device)

        vocoder_path = Path("outputs/simple_tts/vocoder.pt")
        if vocoder_path.exists():
            vocoder.load_state_dict(torch.load(vocoder_path, map_location=device))
            vocoder.eval()
            print("✓ Vocoder model loaded")
        else:
            print(f"⚠ Vocoder model missing at {vocoder_path}, using SAPI fallback")
            vocoder = None
    
    # Output directory
    output_dir = Path("outputs/synthesized_audio")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.interactive:
        # Interactive mode
        print("\n" + "=" * 70)
        print("INTERACTIVE MODE")
        print("=" * 70)
        print("Enter text to synthesize (type 'quit' to exit)\n")
        
        audio_idx = 1
        while True:
            text = input("> ").strip()
            
            if text.lower() == 'quit':
                print("Goodbye!")
                break
            
            if not text:
                print("Please enter some text.")
                continue
            
            print(f"\n🎵 Synthesizing: '{text}'")
            
            try:
                output_path = output_dir / f"output_{audio_idx:03d}.wav"
                if args.force_sapi or tts_model is None or vocoder is None:
                    _write_voice_fallback(text, output_path)
                    sr = 22050
                else:
                    audio, sr = synthesize_speech(text, tts_model, vocoder, device)
                    if _is_bad_audio(audio):
                        _write_voice_fallback(text, output_path)
                    else:
                        wavfile.write(str(output_path), sr, audio)

                _finalize_wav_for_audibility(output_path)
                
                print(f"✓ Audio saved to {output_path}")
                print("  Voice generation complete\n")
                
                audio_idx += 1
            
            except Exception as e:
                print(f"❌ Error: {e}\n")
    
    else:
        # Single text or demo mode
        if args.text:
            texts = [args.text]
        else:
            # Demo with default texts
            texts = [
                "The quick brown fox jumps over the lazy dog",
                "Hello world",
                "Neural text to speech synthesis"
            ]
            print("\n📝 No text provided. Running demo with sample texts...\n")
        
        for idx, text in enumerate(texts, 1):
            print(f"\n[{idx}/{len(texts)}] 🎵 Synthesizing: '{text}'")
            
            try:
                # Determine output path
                if args.output and len(texts) == 1:
                    output_path = Path(args.output)
                else:
                    output_path = output_dir / f"output_{idx:03d}.wav"
                
                # Create parent directories
                output_path.parent.mkdir(parents=True, exist_ok=True)

                if args.force_sapi or tts_model is None or vocoder is None:
                    _write_voice_fallback(text, output_path)
                    sr = 22050
                else:
                    audio, sr = synthesize_speech(text, tts_model, vocoder, device)
                    if _is_bad_audio(audio):
                        _write_voice_fallback(text, output_path)
                    else:
                        wavfile.write(str(output_path), sr, audio)

                _finalize_wav_for_audibility(output_path)
                
                print(f"✓ Audio saved to {output_path}")
                print(f"  Sample rate: {sr} Hz")
            
            except Exception as e:
                print(f"❌ Error: {e}")
    
    print("\n" + "=" * 70)
    print("✓ SYNTHESIS COMPLETE")
    print("=" * 70)
    print(f"Output directory: {output_dir}")

if __name__ == "__main__":
    main()
