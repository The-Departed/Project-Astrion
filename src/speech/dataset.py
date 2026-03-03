"""
Dataset loader for LJSpeech and other TTS datasets.

Supports loading audio files and corresponding text transcripts for training
Tacotron 2 acoustic model and WaveGlow vocoder.
"""
import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
import numpy as np
from pathlib import Path
import pandas as pd
from .text_frontend import normalize_text
from .g2p import text_to_phonemes
from .tokenizer import PhonemeTokenizer


class LJSpeechDataset(Dataset):
    """
    LJSpeech Dataset Loader
    
    LJSpeech is a public domain speech dataset consisting of 13,100 short audio clips
    of a single speaker reading passages from 7 non-fiction books. Total duration: ~24 hours.
    
    Download from: https://keithito.com/LJ-Speech-Dataset/
    
    Directory structure:
        LJSpeech-1.1/
            ├── metadata.csv
            └── wavs/
                ├── LJ001-0001.wav
                ├── LJ001-0002.wav
                └── ...
    """
    
    def __init__(self, root_dir, tokenizer=None, sample_rate=22050, hop_length=256, 
                 n_mels=80, max_text_len=190, max_mel_len=870):
        """
        Args:
            root_dir: Path to LJSpeech-1.1 directory
            tokenizer: PhonemeTokenizer instance
            sample_rate: Audio sample rate (Hz)
            hop_length: Hop length for mel spectrogram
            n_mels: Number of mel frequency bins
            max_text_len: Maximum phoneme sequence length
            max_mel_len: Maximum mel frame length
        """
        self.root_dir = Path(root_dir)
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.max_text_len = max_text_len
        self.max_mel_len = max_mel_len
        
        # Load metadata
        metadata_path = self.root_dir / "metadata.csv"
        if not metadata_path.exists():
            raise FileNotFoundError(f"metadata.csv not found in {root_dir}")
        
        # Parse metadata: filename|text|normalized_text
        self.data = []
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 2:
                    filename = parts[0]
                    text = parts[1] if len(parts) == 2 else parts[2]
                    self.data.append((filename, text))
        
        print(f"✓ Loaded {len(self.data)} samples from LJSpeech dataset")
        
        # Initialize tokenizer
        self.tokenizer = tokenizer
        
        # Mel spectrogram transform
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=0,
            f_max=8000
        )
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        Returns:
            phoneme_ids: Tensor of phoneme token IDs [T_text]
            mel: Mel spectrogram [T_mel, 80]
            audio: Raw audio waveform [T_audio]
            text: Original text string
        """
        filename, text = self.data[idx]
        
        # Load audio
        audio_path = self.root_dir / "wavs" / f"{filename}.wav"
        waveform, sr = torchaudio.load(audio_path)
        
        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # Convert stereo to mono if needed
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        audio = waveform.squeeze(0)  # [T_audio]
        
        # Compute mel spectrogram
        mel = self.mel_transform(waveform).squeeze(0).T  # [T_mel, 80]
        
        # Convert to log scale
        mel = torch.log(torch.clamp(mel, min=1e-5))
        
        # Text preprocessing: normalize → phonemes → tokens
        normalized_text = normalize_text(text)
        phonemes = text_to_phonemes(normalized_text)
        
        if self.tokenizer:
            phoneme_ids = self.tokenizer.encode(phonemes)
        else:
            # If no tokenizer, return phoneme string
            phoneme_ids = phonemes
        
        return {
            'phoneme_ids': phoneme_ids,
            'mel': mel,
            'audio': audio,
            'text': text,
            'phoneme_text': phonemes
        }


def collate_fn(batch):
    """
    Custom collate function for batching variable-length sequences.
    Pads sequences to the maximum length in the batch.
    """
    # Get max lengths in this batch
    max_text_len = max([item['phoneme_ids'].shape[0] for item in batch])
    max_mel_len = max([item['mel'].shape[0] for item in batch])
    max_audio_len = max([item['audio'].shape[0] for item in batch])
    
    batch_size = len(batch)
    
    # Initialize padded tensors
    phoneme_ids_padded = torch.zeros(batch_size, max_text_len, dtype=torch.long)
    mel_padded = torch.zeros(batch_size, max_mel_len, 80)
    audio_padded = torch.zeros(batch_size, max_audio_len)
    
    text_lengths = torch.zeros(batch_size, dtype=torch.long)
    mel_lengths = torch.zeros(batch_size, dtype=torch.long)
    audio_lengths = torch.zeros(batch_size, dtype=torch.long)
    
    texts = []
    phoneme_texts = []
    
    # Fill padded tensors
    for i, item in enumerate(batch):
        phoneme_ids = item['phoneme_ids']
        mel = item['mel']
        audio = item['audio']
        
        text_len = phoneme_ids.shape[0]
        mel_len = mel.shape[0]
        audio_len = audio.shape[0]
        
        phoneme_ids_padded[i, :text_len] = phoneme_ids
        mel_padded[i, :mel_len, :] = mel
        audio_padded[i, :audio_len] = audio
        
        text_lengths[i] = text_len
        mel_lengths[i] = mel_len
        audio_lengths[i] = audio_len
        
        texts.append(item['text'])
        phoneme_texts.append(item['phoneme_text'])
    
    return {
        'phoneme_ids': phoneme_ids_padded,
        'mel': mel_padded,
        'audio': audio_padded,
        'text_lengths': text_lengths,
        'mel_lengths': mel_lengths,
        'audio_lengths': audio_lengths,
        'texts': texts,
        'phoneme_texts': phoneme_texts
    }


def get_ljspeech_dataloader(root_dir, tokenizer, batch_size=32, shuffle=True, 
                            num_workers=4, **kwargs):
    """
    Create DataLoader for LJSpeech dataset.
    
    Args:
        root_dir: Path to LJSpeech-1.1 directory
        tokenizer: PhonemeTokenizer instance
        batch_size: Batch size
        shuffle: Whether to shuffle the dataset
        num_workers: Number of worker threads for data loading
        **kwargs: Additional arguments for LJSpeechDataset
    
    Returns:
        DataLoader instance
    """
    dataset = LJSpeechDataset(root_dir, tokenizer, **kwargs)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    return dataloader
