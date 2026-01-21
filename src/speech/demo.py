"""
TTS Entry Point: Main demo script.
"""
import os
import sys

# Ensure the 'src' directory is in the path for module imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.speech.model import TTSModel

def main():
    print("=============================================================")
    print("NEURAL TEXT-TO-SPEECH (TTS) DEMO")
    print("=============================================================")
    
    # 1. Initialize the Model
    try:
        model = TTSModel()
    except Exception as e:
        print(f"Error initializing TTS Model: {e}")
        return

    # 2. Get User Input
    print("\n[Project-Astrion Speech Engine Ready]")
    text = input("Enter text to convert to speech (default: 'Hello world'): ").strip()
    if not text:
        text = "Hello world"
    
    output_filename = "output.wav"
    
    # 3. Synthesize
    print("\nSynthesizing audio... (using random weights unless pretrained provided)")
    try:
        model.synthesize(text, output_filename)
        print(f"\nSUCCESS: '{output_filename}' has been generated.")
    except Exception as e:
        print(f"FAILED: An error occurred during synthesis: {e}")

    print("=============================================================")

if __name__ == "__main__":
    main()
