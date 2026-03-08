class FrameSampler:
    """Sample frames to reduce compute cost."""
    def __init__(self, sample_rate: int = 5):
        self.sample_rate = sample_rate
        self.frame_count = 0

    def should_process(self) -> bool:
        """Returns True if the current frame should be fully detected."""
        process = self.frame_count % self.sample_rate == 0
        self.frame_count += 1
        return process
