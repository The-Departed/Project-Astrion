"""
Command-line video reasoning: a video file, or a camera index such as 0.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.inference.realtime_pipeline import describe  # noqa: E402
from src.pipeline import MAX_VIDEO_FRAMES, perceive_frames, perceive_video  # noqa: E402
from src.reasoning.qa_engine import QAEngine  # noqa: E402
from src.speech.tts import speak  # noqa: E402
from src.video.frame_sampler import FrameSampler  # noqa: E402

LOGGER = logging.getLogger(__name__)


def camera_frames(index: int, max_frames: int, sample_rate: int = 5):
    """Yields (seconds since start, image) from a live camera."""
    import cv2

    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise ValueError(f"Could not open camera {index}")
    sampler, start, taken = FrameSampler(sample_rate), time.time(), 0
    try:
        while taken < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if sampler.should_process():
                taken += 1
                yield time.time() - start, Image.fromarray(frame[:, :, ::-1])
    finally:
        cap.release()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to video file or camera index (e.g. 0)")
    parser.add_argument("--query", help="Question to ask after processing")
    parser.add_argument("--max_frames", type=int, default=MAX_VIDEO_FRAMES,
                        help="Frames to analyse, spread over the whole clip")
    parser.add_argument("--speech", help="Also write the spoken answer to this WAV file")
    args = parser.parse_args()

    if args.video.isdigit():
        scene = perceive_frames(camera_frames(int(args.video), args.max_frames))
    else:
        scene = perceive_video(args.video, max_frames=args.max_frames)
    for warning in scene["warnings"]:
        LOGGER.warning(warning)
    print(f"Scene graph: {scene['enriched_sg_path']} ({scene['frames_processed']} frames)")
    print("Timeline:\n" + (scene["temporal_context"] or "nothing changed"))

    if args.query:
        engine = QAEngine(scene["enriched_sg_path"])
        try:
            result = engine.explain(args.query)
        finally:
            engine.close()
        print(describe(result))
        if args.speech:
            speak(result.answer, args.speech)


if __name__ == "__main__":
    main()
