from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class CTCSTTModel(nn.Module):
    def __init__(self, n_mels: int, vocab_size: int, hidden_size: int = 256, num_layers: int = 3) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.bigru = nn.GRU(
            input_size=n_mels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.proj = nn.Linear(hidden_size * 2, vocab_size)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, mel: torch.Tensor, input_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        packed = pack_padded_sequence(
            mel,
            lengths=input_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, _ = self.bigru(packed)
        outputs, output_lengths = pad_packed_sequence(packed_outputs, batch_first=True)
        logits = self.proj(outputs)
        log_probs = self.log_softmax(logits)
        log_probs = log_probs.transpose(0, 1)
        return log_probs, output_lengths


def build_ctc_loss(blank_token_id: int) -> nn.CTCLoss:
    return nn.CTCLoss(blank=blank_token_id, zero_infinity=True)
