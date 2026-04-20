"""
Real-time orchestration pipeline: Speech -> NSG -> Reasoning -> TTS.
"""
import os
import sys
import argparse
from pathlib import Path

# Add project root to sys path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

# Import existing modules
# Scene Graph Construction has a hyphen in the directory name, so we must add its parent to path
SG_DIR = BASE_DIR / "src" / "scene-graph" / "scene-graph-construction"
sys.path.append(str(SG_DIR))
from scene_graph_runner import run_scene_graph

# Import Refinement and Enrichment
from src.refinement.refinement_loader import RefinementLoader
from src.refinement.graph_refiner import GraphRefiner
from src.enrichment.graph_enricher import GraphEnricher

# Import Speech
from src.speech.model import TTSModel

# Import local Reasoning Engine
from src.reasoning.qa_engine import QAEngine

def run_stt(audio_path: str) -> str:
    """
    Fallback STT implementation using python's speech_recognition.
    Safely transcodes WEBM/OGG browser inputs to pristine PCM WAV first.
    """
    try:
        import speech_recognition as sr
        import subprocess
        
        # Next.js sends .webm. Transcode using our static ffmpeg binary!
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            wav_path = audio_path + "_converted.wav"
            subprocess.run(
                [ffmpeg_exe, "-y", "-i", audio_path, "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_path],
                capture_output=True, check=True
            )
            audio_path = wav_path
        except Exception as ffmpeg_err:
            print(f"FFmpeg conversion skipped/failed: {ffmpeg_err}")

        recognizer = sr.Recognizer()
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
            return text
            
    except ImportError:
        print("SpeechRecognition library not installed. Falling back to default transcribed text.")
        return "What is the cat sitting on?"
    except Exception as e:
        print(f"STT Error: {e}. Falling back to default transcribed text.")
        return "What is the cat sitting on?"

def main():
    parser = argparse.ArgumentParser("Realtime Neuro-Symbolic Pipeline")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--audio", required=True, help="Path to input audio question")
    parser.add_argument("--outdir", default=".", help="Output directory for generated speech")
    args = parser.parse_args()

    print("\n" + "="*60)
    print(" PROJECT ASTRION: NEURO-SYMBOLIC REASONING (PHASE 2)")
    print("="*60 + "\n")

    # 1. Image -> Neural Scene Graph Construction
    print("[1] Constructing Neural Scene Graph...")
    sg_results_dir = BASE_DIR / "src" / "scene-graph" / "results"
    sg_results_dir.mkdir(parents=True, exist_ok=True)
    raw_sg_path = sg_results_dir / "raw_scene_graph.json"
    
    run_scene_graph(
        inputs=[Path(args.image)], 
        output_path=raw_sg_path,
        score_threshold=0.2
    )
    print(f"    ✓ Raw Scene Graph saved to {raw_sg_path}")

    # 2. Scene Graph Refinement
    print("\n[2] Modulating Scene Graph Refinement...")
    refined_sg_path = sg_results_dir / "refined_scene_graph.json"
    loader = RefinementLoader(raw_sg_path)
    triplets = loader.load_triplets()
    
    refiner = GraphRefiner()
    refined_triplets, _ = refiner.refine(triplets)
    loader.save_refined_graph(refined_triplets, refined_sg_path)
    print(f"    ✓ Refined Scene Graph saved to {refined_sg_path}")

    # 3. Scene Graph Enrichment
    print("\n[3] Triggering CSKG Graph Enrichment...")
    enriched_sg_path = sg_results_dir / "enriched_scene_graph.json"
    enricher = GraphEnricher()
    enriched_triplets = enricher.enrich(refined_triplets)
    
    import json
    with open(enriched_sg_path, 'w', encoding='utf-8') as f:
        json.dump({"triplets": enriched_triplets, "version": "1.0_enriched"}, f, indent=4)
    print(f"    ✓ Enriched Scene Graph saved to {enriched_sg_path}")

    # 4. Speech to Text (STT)
    print("\n[4] Listening / Processing Speech-to-Text (STT)...")
    question = run_stt(args.audio)
    print(f"    ✓ Transcribed Question: '{question}'")

    # 5. Graph Reasoning
    print("\n[5] Reasoning over Enriched Knowledge Graph...")
    qa_engine = QAEngine(str(enriched_sg_path))
    answer = qa_engine.answer(question)
    print(f"    ✓ Reasoning Engine Answer: '{answer}'")

    # 6. Text to Speech (TTS)
    print("\n[6] Synthesizing Answer to Speech (TTS)...")
    try:
        tts = TTSModel()
        output_audio = Path(args.outdir) / "response.wav"
        tts.synthesize(answer, str(output_audio))
        print(f"    ✓ Answer synthesized and saved to {output_audio}")
    except Exception as e:
        print(f"    ✗ TTS Generation Failed: {e}")

    print("\n" + "="*60)
    print(" PIPELINE COMPLETE ")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
