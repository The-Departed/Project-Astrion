"""
Command-line pipeline: image + spoken or typed question -> scene graph -> reasoning -> speech.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.pipeline import perceive_image  # noqa: E402
from src.reasoning.qa_engine import QAEngine  # noqa: E402
from src.speech.stt import SpeechRecognitionError, transcribe  # noqa: E402
from src.speech.tts import speak  # noqa: E402


def describe(result) -> str:
    """Printable answer with the evidence behind it."""
    lines = [f"Answer: {result.answer}", f"Method: {result.method}" + (f" ({result.note})" if result.note else "")]
    if result.cypher:
        lines.append(f"Cypher: {result.cypher}")
    for fact in result.facts:
        lines.append("  - " + (fact.get("text") or f"{fact['subject']} {fact['predicate']} {fact['object']}"))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to input image")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", help="Path to a recorded question")
    source.add_argument("--question", help="A typed question")
    parser.add_argument("--outdir", default=".", help="Output directory for generated speech")
    parser.add_argument("--no-speech", action="store_true", help="Print the answer without synthesising it")
    args = parser.parse_args()

    scene = perceive_image(Image.open(args.image))
    for warning in scene["warnings"]:
        print(f"Warning: {warning}")
    print(f"Scene graph: {scene['enriched_sg_path']} ({len(scene['raw_triplets'])} raw, "
          f"{len(scene['refined_triplets'])} refined, {len(scene['enriched_triplets'])} enriched triplets)")

    try:
        question = args.question or transcribe(args.audio)
    except SpeechRecognitionError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Question: {question}")

    engine = QAEngine(scene["enriched_sg_path"])
    try:
        result = engine.explain(question)
    finally:
        engine.close()
    print(describe(result))

    if not args.no_speech:
        output = Path(args.outdir) / "response.wav"
        try:
            speak(result.answer, str(output))
            print(f"Speech: {output}")
        except Exception as error:
            print(f"Speech synthesis failed: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
