from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchaudio

try:
    from .model import CTCSTTModel
    from .utils import CharTokenizer, STTConfig, collapse_ctc_predictions
except ImportError:
    from model import CTCSTTModel
    from utils import CharTokenizer, STTConfig, collapse_ctc_predictions


def compute_log_mel(audio_path: str | Path, config: STTConfig) -> torch.Tensor:
    waveform, sample_rate = torchaudio.load(str(audio_path))
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != config.sample_rate:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=sample_rate,
            new_freq=config.sample_rate,
        )
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        f_min=0.0,
        f_max=8000.0,
    )
    mel = mel_transform(waveform).squeeze(0).transpose(0, 1)
    return torch.log(torch.clamp(mel, min=1e-5))


def load_stt_checkpoint(model_path: str | Path, device: torch.device) -> tuple[CTCSTTModel, CharTokenizer, STTConfig]:
    checkpoint = torch.load(model_path, map_location=device)
    tokenizer = CharTokenizer.from_dict(checkpoint["tokenizer"])
    config = STTConfig(**checkpoint["config"])

    model = CTCSTTModel(
        n_mels=config.n_mels,
        vocab_size=tokenizer.vocab_size,
        hidden_size=checkpoint.get("hidden_size", 256),
        num_layers=checkpoint.get("num_layers", 3),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, tokenizer, config


def transcribe_audio(audio_path: str | Path, model_path: str | Path, device: torch.device | None = None) -> str:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, config = load_stt_checkpoint(model_path, device)

    mel = compute_log_mel(audio_path, config)
    mel = mel.unsqueeze(0).to(device)
    input_lengths = torch.tensor([mel.size(1)], dtype=torch.long, device=device)

    with torch.no_grad():
        log_probs, _ = model(mel, input_lengths)
        predictions = torch.argmax(log_probs, dim=-1).squeeze(1).tolist()

    collapsed = collapse_ctc_predictions(predictions, blank_id=tokenizer.blank_id)
    return tokenizer.decode(collapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CTC STT inference on a WAV file")
    parser.add_argument("--audio", required=True, help="Path to input audio (wav)")
    default_model = Path(__file__).resolve().parent / "stt_model.pt"
    parser.add_argument("--model", default=str(default_model), help="Path to trained STT checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text = transcribe_audio(args.audio, args.model, device=device)
    print(text)


if __name__ == "__main__":
    main()
