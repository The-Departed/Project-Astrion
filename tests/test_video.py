from src.video.graph_memory import GraphMemory
from src.video.object_tracker import ObjectTracker
from src.video.temporal_graph_builder import TemporalGraphBuilder
from conftest import triplet


def test_tracker_keeps_names_through_reordering_jumps_and_gaps():
    tracker = ObjectTracker()
    a, b = [0, 0, 100, 100], [300, 0, 400, 100]
    assert tracker.update([("dog", a), ("dog", b)]) == ["dog_1", "dog_2"]
    moved = [60, 0, 160, 100]
    assert tracker.update([("dog", b), ("dog", moved)]) == ["dog_2", "dog_1"]
    assert tracker.update([("dog", b)]) == ["dog_2"]
    assert tracker.update([("dog", moved), ("cat", moved)]) == ["dog_1", "cat_1"]
    assert tracker.update([("dog", [900, 900, 950, 950])]) == ["dog_3"]


def test_events_are_ordered_and_slow_movement_adds_up():
    builder, memory, previous = TemporalGraphBuilder(movement_threshold=25), GraphMemory(), []
    table = [300, 200, 500, 300]
    for step in range(6):
        ball = [step * 10, 0, step * 10 + 20, 20]
        graph = [triplet("ball_1", "left_of", "table_1", ball, table)]
        if step == 5:
            graph = [triplet("cup_1", "on", "table_1", [310, 180, 330, 205], table)]
        memory.add_graph(graph, builder.build(previous, graph, step, first=step == 0), step)
        previous = graph
    texts = [(e["time_s"], e["text"]) for e in memory.events()]
    assert texts == [(0, "ball_1 is visible at the start"), (0, "table_1 is visible at the start"),
                     (3, "ball_1 moved right"), (5, "cup_1 appeared"), (5, "ball_1 disappeared")]
    merged = {t["subject"]: t for t in memory.merged_triplets()}
    assert (merged["ball_1"]["first_seen_s"], merged["ball_1"]["last_seen_s"], merged["ball_1"]["frames_seen"]) == (0, 4, 5)


def test_relation_change_is_reported_once():
    a, b = [0, 0, 10, 10], [20, 0, 30, 10]
    before = [triplet("a_1", "left_of", "b_1", a, b), triplet("b_1", "right_of", "a_1", b, a)]
    after = [triplet("a_1", "above", "b_1", a, b), triplet("b_1", "under", "a_1", b, a)]
    events = TemporalGraphBuilder().build(before, after, 1.0)
    assert [e["text"] for e in events] == ["a_1 went from being left_of to above b_1"]


def test_sampling_covers_the_whole_clip():
    from conftest import ROOT
    from src.video.frame_sampler import sample_video

    samples = list(sample_video(ROOT / "src/scene-graph/results/uploaded_temp.mp4", max_samples=8))
    assert len(samples) == 8
    assert samples[0][0] == 0 and samples[-1][1] > 4.8  # a 5 s clip
