"""
TTS Entry Point: Interactive demo with NVIDIA Tacotron 2 Acoustic Model (Trained from Scratch).

Two-Stage Neural Text-to-Speech Pipeline:
1. Text Frontend (NVIDIA English Cleaners): Normalize raw text
   - Expands abbreviations, numbers, punctuation, and symbols
   - Standardizes format suitable for TTS models

2. Acoustic Model (NVIDIA Tacotron 2): Text/Phonemes → Mel Spectrograms
   - Uses attention-based sequence-to-sequence modeling
   - Trained from scratch on LJSpeech dataset (22.5 kHz, ~24 hours)

3. Vocoder (NVIDIA WaveGlow): Mel Spectrograms → Audio Waveforms
   - Flow-based neural vocoder using invertible transformations
   - Gaussian sampling for high-quality audio generation
   - Trained from scratch on LJSpeech dataset
"""
import os
import sys

# Ensure the 'src' directory is in the path for module imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.speech.model import TTSModel

def main():
    print("\n" + "="*70)
    print(" PROJECT ASTRION: Neural Text-to-Speech Engine")
    print(" Powered by NVIDIA Tacotron 2 & WaveGlow")
    print("="*70)
    
    # 1. Initialize the Model (Once)
    print("\n[Initializing Speech Synthesis Engine...]")
    try:
        model = TTSModel()
    except Exception as e:
        print(f"✗ Error initializing TTS Model: {e}")
        import traceback
        traceback.print_exc()
        return

    # 2. Interactive Loop
    print("\n" + "="*70)
    print("Starting Interactive Mode")
    print("="*70)
    print("\nEnter text to synthesize (or type 'exit' to quit):\n")
    
    output_counter = 0
    
    while True:
        prompt = "Text > "
        text = input(prompt).strip()
        
        if not text:
            continue
        
        if text.lower() in ['exit', 'quit', 'q']:
            print("\nGoodbye!")
            break
        
        # Generate output filename with counter
        output_counter += 1
        output_filename = f"output_{output_counter:03d}.wav"
        
        # 3. Synthesize
        try:
            print()
            model.synthesize(text, output_filename)
            print(f"\n✓ Audio file path: {os.path.abspath(output_filename)}")
            print()
            
        except Exception as e:
            print(f"\n✗ Synthesis failed: {e}")
            import traceback
            traceback.print_exc()
            print()

    print("\n" + "="*70)
    print("Speech Synthesis Engine Shutting Down")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
