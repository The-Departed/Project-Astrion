"""
TTS Entry Point.
CLI for generating audio files.
"""

import argparse
from src.speech.inference import TTSInference

def main():
    parser = argparse.ArgumentParser(description="Neural TTS Generator")
    parser.add_argument("text", type=str, help="Text to convert to speech")
    parser.add_argument("--output", "-o", type=str, default="speech_output.wav", help="Output WAV file name")
    parser.add_argument("--weights", "-w", type=str, default=None, help="Path to model weights (.pth)")
    
    args = parser.parse_args()
    
    pipeline = TTSInference(model_path=args.weights)
    pipeline.run(args.text, args.output)

if __name__ == "__main__":
    main()
