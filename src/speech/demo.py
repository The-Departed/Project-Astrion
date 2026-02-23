"""
TTS Entry Point: Main demo script with Real Pretrained Models.
"""
import os
import sys

# Ensure the 'src' directory is in the path for module imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.speech.model import TTSModel

def main():
    print("====================================")
    print(" Neural TTS Demo (Project Astrion)")
    print("====================================")
    
    # 1. Initialize the Model (Once)
    print("\n[Project-Astrion Speech Engine Initializing...]")
    try:
        model = TTSModel()
        print("[Initialization Complete]")
    except Exception as e:
        print(f"Error initializing TTS Model: {e}")
        import traceback
        traceback.print_exc()
        return

    # 2. Interactive Loop
    while True:
        print("\nEnter text (or 'exit' to quit):")
        text = input("> ").strip()
        
        if not text:
            continue
        if text.lower() in ['exit', 'quit', 'q']:
            break
            
        output_filename = "output.wav"
        
        # 3. Synthesize
        try:
            model.synthesize(text, output_filename)
            # On Windows, we can use 'start' to play if user wants, 
            # but usually just printing the path is safer for a demo.
            print(f"Audio path: {os.path.abspath(output_filename)}")
        except Exception as e:
            print(f"FAILED: An error occurred during synthesis: {e}")
            import traceback
            traceback.print_exc()

    print("\nGoodbye!")

if __name__ == "__main__":
    main()
