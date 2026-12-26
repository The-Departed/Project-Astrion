"""Text-to-speech entry point that loads the voice model only once."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _model():
    from src.speech.model import TTSModel

    return TTSModel()


def speak(text: str, output_path: str) -> str:
    return _model().synthesize(text, str(output_path))
