from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch


@dataclass(frozen=True)
class STTConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    blank_token: str = "<blank>"
    pad_token: str = "<pad>"


class CharTokenizer:
    def __init__(self, alphabet: str | None = None, config: STTConfig | None = None) -> None:
        self.config = config or STTConfig()
        if alphabet is None:
            alphabet = "abcdefghijklmnopqrstuvwxyz'?!.,:; -"

        symbols = [self.config.blank_token, self.config.pad_token] + list(dict.fromkeys(alphabet))
        self.id_to_token: List[str] = symbols
        self.token_to_id: Dict[str, int] = {ch: idx for idx, ch in enumerate(symbols)}

    @property
    def blank_id(self) -> int:
        return self.token_to_id[self.config.blank_token]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.config.pad_token]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def normalize_text(self, text: str) -> str:
        text = text.lower().strip()
        normalized = []
        for ch in text:
            if ch in self.token_to_id:
                normalized.append(ch)
            elif ch.isspace():
                normalized.append(" ")
        return "".join(normalized)

    def encode(self, text: str) -> List[int]:
        normalized = self.normalize_text(text)
        return [self.token_to_id[ch] for ch in normalized if ch in self.token_to_id and ch not in {self.config.blank_token, self.config.pad_token}]

    def decode(self, token_ids: List[int]) -> str:
        out = []
        for token_id in token_ids:
            if token_id in (self.blank_id, self.pad_id):
                continue
            if 0 <= token_id < len(self.id_to_token):
                out.append(self.id_to_token[token_id])
        return "".join(out).strip()

    def to_dict(self) -> Dict[str, object]:
        return {
            "id_to_token": self.id_to_token,
            "config": {
                "sample_rate": self.config.sample_rate,
                "n_fft": self.config.n_fft,
                "hop_length": self.config.hop_length,
                "n_mels": self.config.n_mels,
                "blank_token": self.config.blank_token,
                "pad_token": self.config.pad_token,
            },
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "CharTokenizer":
        cfg = payload.get("config", {})
        config = STTConfig(
            sample_rate=int(cfg.get("sample_rate", 22050)),
            n_fft=int(cfg.get("n_fft", 1024)),
            hop_length=int(cfg.get("hop_length", 256)),
            n_mels=int(cfg.get("n_mels", 80)),
            blank_token=str(cfg.get("blank_token", "<blank>")),
            pad_token=str(cfg.get("pad_token", "<pad>")),
        )
        obj = cls(alphabet="", config=config)
        id_to_token = payload.get("id_to_token")
        if not isinstance(id_to_token, list):
            raise ValueError("Invalid tokenizer payload: id_to_token must be a list")
        obj.id_to_token = [str(token) for token in id_to_token]
        obj.token_to_id = {token: idx for idx, token in enumerate(obj.id_to_token)}
        return obj


def collapse_ctc_predictions(token_ids: List[int], blank_id: int) -> List[int]:
    collapsed: List[int] = []
    prev = None
    for token_id in token_ids:
        if token_id == blank_id:
            prev = None
            continue
        if token_id != prev:
            collapsed.append(token_id)
            prev = token_id
    return collapsed


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
