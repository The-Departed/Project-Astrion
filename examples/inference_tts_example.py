"""
Example inference script for generating speech from trained TTS models.

This script demonstrates how to use trained Tacotron 2 and WaveGlow models
to synthesize speech from text.

Usage:
    # Generate speech with trained models
    python examples/inference_tts_example.py \
        "Hello, this is a test." \
        --acoustic_checkpoint outputs/training/acoustic/final_model.pt \
        --vocoder_checkpoint outputs/training/vocoder/final_model.pt \
        --output output.wav
    
    # Interactive mode
    python examples/inference_tts_example.py --interactive \
        --acoustic_checkpoint outputs/training/acoustic/final_model.pt \
        --vocoder_checkpoint outputs/training/vocoder/final_model.pt
"""

import torch
import argparse
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.speech.model import TTSModel


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Generate speech from trained TTS models')
    parser.add_argument('text', nargs='?', default=None,
                       help='Text to synthesize')
    parser.add_argument('--acoustic_checkpoint', type=str, required=True,
                       help='Path to trained acoustic model checkpoint')
    parser.add_argument('--vocoder_checkpoint', type=str, required=True,
                       help='Path to trained vocoder checkpoint')
    parser.add_argument('--output', type=str, default='output.wav',
                       help='Output audio file path')
    parser.add_argument('--interactive', action='store_true',
                       help='Interactive mode (read text from stdin)')
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda'], default=None,
                       help='Device to use (auto-detect by default)')
    
    args = parser.parse_args()
    
    # Verify checkpoints exist
    acoustic_ckpt = Path(args.acoustic_checkpoint)
    vocoder_ckpt = Path(args.vocoder_checkpoint)
    
    if not acoustic_ckpt.exists():
        print(f"❌ Error: Acoustic checkpoint not found: {args.acoustic_checkpoint}")
        return
    
    if not vocoder_ckpt.exists():
        print(f"❌ Error: Vocoder checkpoint not found: {args.vocoder_checkpoint}")
        return
    
    print(f"✓ Found checkpoints:")
    print(f"  - Acoustic: {acoustic_ckpt}")
    print(f"  - Vocoder: {vocoder_ckpt}")
    
    # Setup device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"✓ Using device: {device}")
    
    # Load models
    print("\n🧠 Loading trained models...")
    try:
        model = TTSModel(
            acoustic_checkpoint=str(acoustic_ckpt),
            vocoder_checkpoint=str(vocoder_ckpt)
        )
        # Set device for model
        model.acoustic.to(device)
        model.vocoder.to(device)
        model.device = device
        print("✓ Models loaded successfully")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*70)
    print("TTS INFERENCE ENGINE")
    print("="*70)
    
    # Inference mode
    if args.interactive:
        print("\nEntering interactive mode. Type text to synthesize (or 'exit' to quit):")
        print("-" * 70)
        
        output_counter = 0
        
        while True:
            try:
                text = input("\n📝 Text: ").strip()
                
                if text.lower() in ['exit', 'quit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                if not text:
                    print("⚠️  Please enter some text")
                    continue
                
                output_counter += 1
                output_file = f"output_{output_counter:03d}.wav"
                
                print(f"\n🎤 Synthesizing...") 
                print(f"   Input: \"{text}\"")
                
                model.synthesize(text, output_file)
                
                print(f"✓ Saved to: {output_file}")
            
            except KeyboardInterrupt:
                print("\n\n👋 Interrupted by user")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                import traceback
                traceback.print_exc()
    
    elif args.text:
        # Single inference
        if not args.text:
            print("❌ Error: No text provided for synthesis")
            return
        
        output_file = args.output
        
        print(f"\n🎤 Synthesizing...")
        print(f"   Input text: \"{args.text}\"")
        print(f"   Output file: {output_file}")
        
        try:
            model.synthesize(args.text, output_file)
            print(f"\n✓ Success! Audio saved to: {Path(output_file).absolute()}")
        except Exception as e:
            print(f"\n❌ Error during synthesis: {e}")
            import traceback
            traceback.print_exc()
            return
    
    else:
        # Default demo text
        demo_texts = [
            "Hello world, how are you today?",
            "This is a test of the text to speech system.",
            "Neural networks are amazing!"
        ]
        
        print("\n🎤 Running demo with sample texts...")
        print("-" * 70)
        
        for i, text in enumerate(demo_texts, 1):
            output_file = f"demo_{i:02d}.wav"
            
            print(f"\n[{i}/{len(demo_texts)}] Synthesizing: \"{text}\"")
            
            try:
                model.synthesize(text, output_file)
                print(f"   ✓ Saved to: {output_file}")
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        print("\n" + "="*70)
        print("✅ Demo complete!")
        print("\nFor interactive mode, run:")
        print(f"  python examples/inference_tts_example.py --interactive \\")
        print(f"    --acoustic_checkpoint {args.acoustic_checkpoint} \\")
        print(f"    --vocoder_checkpoint {args.vocoder_checkpoint}")


if __name__ == "__main__":
    main()
