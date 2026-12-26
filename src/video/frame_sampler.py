from typing import Iterator, Tuple


class FrameSampler:
    """Sample every n-th frame of a live stream to reduce compute cost."""

    def __init__(self, sample_rate: int = 5):
        self.sample_rate = sample_rate
        self.frame_count = 0

    def should_process(self) -> bool:
        """Returns True if the current frame should be fully detected."""
        process = self.frame_count % self.sample_rate == 0
        self.frame_count += 1
        return process


def _frame_total(cap) -> int:
    import cv2

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total > 0:
        return total
    total = 0  # e.g. browser-recorded WebM files carry no frame count
    while cap.grab():
        total += 1
    return total


def sample_video(path: str, max_samples: int = 16, samples_per_second: float = 4.0
                 ) -> Iterator[Tuple[int, float, "object"]]:
    """Yields (frame_index, time_in_seconds, frame) spread evenly over the whole clip.

    Short clips are sampled at ``samples_per_second``; longer ones are thinned out so that
    no more than ``max_samples`` frames are processed.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    total = _frame_total(cap)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps <= 240 else 30.0
    cap.release()
    if total <= 0:
        raise ValueError("The video contains no readable frames.")

    wanted = max(2, min(max_samples, round(total / fps * samples_per_second)))
    count = min(total, wanted)
    indices = {round(k * (total - 1) / max(1, count - 1)) for k in range(count)}

    cap = cv2.VideoCapture(str(path))
    try:
        for index in range(max(indices) + 1):
            if not cap.grab():
                break
            if index in indices:
                ok, frame = cap.retrieve()
                if ok:
                    yield index, index / fps, frame
    finally:
        cap.release()
