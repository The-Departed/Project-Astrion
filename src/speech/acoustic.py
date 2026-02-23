"""
Acoustic Model wrapping pretrained Glow-TTS.
"""
import torch
import torch.nn as nn
from TTS.utils.manage import ModelManager
from TTS.config import load_config
from TTS.tts.models.glow_tts import GlowTTS

class AcousticModel(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        model_name = "tts_models/en/ljspeech/glow-tts"
        
        print(f"Loading pretrained acoustic model: {model_name}...")
        manager = ModelManager()
        model_path, config_path, _ = manager.download_model(model_name)
        
        self.config = load_config(config_path)
        self.model = GlowTTS.init_from_config(self.config)
        self.model.load_checkpoint(self.config, model_path, eval=True)
        self.model.to(device)
        self.model.eval()

    def forward(self, phoneme_ids):
        """
        Input: [1, T_text] phoneme IDs
        Output: [1, T_mel, 80] mel spectrogram
        """
        # Explicitly calculate lengths for the model
        lengths = torch.LongTensor([phoneme_ids.shape[1]]).to(self.device)
        
        with torch.no_grad():
            # Glow-TTS expects aux_input for metadata like lengths
            outputs = self.model.inference(phoneme_ids, aux_input={'x_lengths': lengths})
            mel = outputs['model_outputs']
        return mel
