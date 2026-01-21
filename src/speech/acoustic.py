"""
Acoustic Model: Simplified FastSpeech-style architecture.
Converts phoneme sequences to Mel Spectrograms.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x

class AcousticModel(nn.Module):
    """
    Inputs: [B, T_text] phoneme IDs
    Outputs: [B, T_mel, 80] mel spectrogram
    """
    def __init__(self, vocab_size, d_model=256, n_blocks=4, n_heads=4, mel_channels=80):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_blocks)])
        
        # Simplified length regulator for inference: repeat each phoneme fixed times
        self.upsample_factor = 5 # 5 mel frames per phoneme approximation
        
        self.mel_linear = nn.Linear(d_model, mel_channels)

    def forward(self, phoneme_ids):
        # phoneme_ids: [B, T_text]
        x = self.embedding(phoneme_ids) # [B, T_text, d_model]
        
        for block in self.blocks:
            x = block(x)
            
        # Simplified Length Regulation (Naive Expansion)
        # In a real FastSpeech model, a duration predictor would determine this.
        B, T, D = x.shape
        # [B, T, D] -> [B, T, upsample_factor, D] -> [B, T * upsample_factor, D]
        x = x.unsqueeze(2).expand(-1, -1, self.upsample_factor, -1).reshape(B, -1, D)
        
        mel = self.mel_linear(x) # [B, T_mel, 80]
        return mel

if __name__ == "__main__":
    model = AcousticModel(vocab_size=100)
    dummy_input = torch.randint(0, 100, (1, 10))
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output mel shape: {output.shape}")
