from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

try:
    from .utils import CharTokenizer, STTConfig
except ImportError:
    from utils import CharTokenizer, STTConfig


class LJSpeechSTTDataset(Dataset):
    def __init__(
        self,
        root_dir: str | Path,
        tokenizer: CharTokenizer | None = None,
        config: STTConfig | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.config = config or STTConfig()
        self.tokenizer = tokenizer or CharTokenizer(config=self.config)

        metadata_path = self.root_dir / "metadata.csv"
        wavs_dir = self.root_dir / "wavs"
        if not metadata_path.exists() or not wavs_dir.exists():
            raise FileNotFoundError(
                f"Expected LJSpeech structure under {self.root_dir} with metadata.csv and wavs/"
            )

        self.rows: List[tuple[str, str]] = []
        with metadata_path.open("r", encoding="utf-8") as file:
            for line in file:
                parts = line.strip().split("|")
                if len(parts) < 2:
                    continue
                file_id = parts[0]
                normalized_text = parts[2] if len(parts) >= 3 else parts[1]
                self.rows.append((file_id, normalized_text))

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.config.sample_rate,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            n_mels=self.config.n_mels,
            f_min=0.0,
            f_max=8000.0,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _load_wave(self, file_id: str) -> torch.Tensor:
        audio_path = self.root_dir / "wavs" / f"{file_id}.wav"
        try:
            waveform, sample_rate = torchaudio.load(audio_path, backend="soundfile")
        except Exception:
            import scipy.io.wavfile
            sample_rate, audio_np = scipy.io.wavfile.read(audio_path)
            waveform = torch.from_numpy(audio_np.astype("float32")).unsqueeze(0)

        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sample_rate != self.config.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sample_rate,
                new_freq=self.config.sample_rate,
            )

        return waveform

    def _wave_to_log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        mel = self.mel_transform(waveform).squeeze(0).transpose(0, 1)
        return torch.log(torch.clamp(mel, min=1e-5))

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        file_id, text = self.rows[index]
        waveform = self._load_wave(file_id)
        mel = self._wave_to_log_mel(waveform)

        text_ids = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        if text_ids.numel() == 0:
            text_ids = torch.tensor([self.tokenizer.token_to_id.get(" ", self.tokenizer.pad_id)], dtype=torch.long)

        input_length = torch.tensor(mel.size(0), dtype=torch.long)
        target_length = torch.tensor(text_ids.size(0), dtype=torch.long)

        return {
            "mel": mel,
            "text_ids": text_ids,
            "input_length": input_length,
            "target_length": target_length,
        }


def stt_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    mels = [item["mel"] for item in batch]
    text_ids = [item["text_ids"] for item in batch]
    input_lengths = torch.stack([item["input_length"] for item in batch])
    target_lengths = torch.stack([item["target_length"] for item in batch])

    mel_padded = pad_sequence(mels, batch_first=True, padding_value=0.0)
    targets_concat = torch.cat(text_ids, dim=0)

    return {
        "mel": mel_padded,
        "targets": targets_concat,
        "input_lengths": input_lengths,
        "target_lengths": target_lengths,
        "target_sequences": text_ids,
    }
