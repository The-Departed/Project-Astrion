# CTC Speech-to-Text (STT) Module

This folder contains a standalone STT pipeline trained from scratch on LJSpeech.

## Design Alignment with Existing TTS

- TTS direction: **Text -> Mel -> Waveform**
- STT direction: **Waveform -> Mel -> Text**
- Shared mel representation:
  - `sample_rate=22050`
  - `n_fft=1024`
  - `hop_length=256`
  - `n_mels=80`
  - log-mel scaling `log(clamp(mel, min=1e-5))`
- Opposite mapping direction:
  - TTS generates mel from language tokens.
  - STT predicts language tokens from mel.
- Different loss functions:
  - TTS acoustic stage typically uses regression losses (e.g., MSE/L1).
  - STT uses **CTC loss** (`nn.CTCLoss`) for unaligned sequence learning.

## Files

- `dataset.py` - LJSpeech dataset loader for CTC training
- `model.py` - 3-layer BiGRU CTC STT model
- `train_stt.py` - Training script with train/validation loop
- `inference.py` - CLI transcription script
- `utils.py` - tokenizer, config, CTC decode helpers
- `web_stt_app.py` - separate Flask app for microphone transcription
- `templates/stt.html` - STT recording UI
- `static/js/recorder.js` - MediaRecorder + upload logic

## Training

```bash
python -m src.speech.stt.train_stt --data_dir /path/to/LJSpeech-1.1 --epochs 25 --output src/speech/stt/stt_model.pt
```

Model is trained from scratch and saves the best checkpoint to `stt_model.pt`.

## CLI Inference

```bash
python -m src.speech.stt.inference --audio sample.wav --model src/speech/stt/stt_model.pt
```

## Web STT App

```bash
python -m src.speech.stt.web_stt_app
```

Open `http://127.0.0.1:5001` and use **Record** / **Stop** to transcribe speech.
