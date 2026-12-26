import io
import shutil
import subprocess
import types
import wave

import pytest
from PIL import Image

from conftest import ROOT, detections
from geometry_relations import infer_geometric_relations
from graph_builder import build_triplets, isolated_triplets
from src import pipeline
from src.speech import stt


class FakeBuilder:
    relations = types.SimpleNamespace(mode="geometry")
    boxes = {"person": [100, 50, 300, 500], "chair": [90, 250, 320, 520]}

    def detect(self, image):
        return detections(**self.boxes)

    def relate(self, image, found):
        if len(found) < 2:
            return isolated_triplets(found)
        return build_triplets(found, infer_geometric_relations(found))

    def build(self, image):
        return self.relate(image, self.detect(image))


@pytest.fixture
def api(monkeypatch, tmp_path, cskg):
    pytest.importorskip("flask_cors")
    from src.inference import api

    monkeypatch.setattr(pipeline, "SCENES_DIR", tmp_path / "scenes")
    monkeypatch.setattr(api, "AUDIO_DIR", tmp_path / "audio")
    monkeypatch.setattr(pipeline, "get_builder", lambda variant=None: FakeBuilder())
    monkeypatch.setattr(pipeline, "CSKGClient", lambda: cskg([("chair", "UsedFor", "resting", 1.0)]))
    monkeypatch.setattr(api, "QAEngine", lambda path: __import__("src.reasoning.qa_engine", fromlist=["QAEngine"])
                        .QAEngine(path, api_key=""))
    monkeypatch.setattr(api, "speak", lambda text, path: open(path, "wb").write(b"RIFF"))
    return api


def png():
    data = io.BytesIO()
    Image.new("RGB", (640, 560)).save(data, "PNG")
    data.seek(0)
    return data


def perceive(client):
    return client.post("/api/perceive", data={"image": (png(), "a.png")}).get_json()


def test_image_question_and_speech(api):
    client = api.app.test_client()
    scene = perceive(client)
    assert any(t["object"] == "resting" for t in scene["enriched_triplets"])
    reply = client.post("/api/reason", data={"scene_id": scene["scene_id"], "question": "Where is the person sitting?"})
    body = reply.get_json()
    assert body["answer"] == "The person is sitting on the chair."
    assert body["facts"][0]["predicate"] == "sitting_on"
    assert client.get(body["audio_url"]).status_code == 200


def test_answer_survives_speech_failure(api, monkeypatch):
    def broken(*_):
        raise RuntimeError("no voice")
    monkeypatch.setattr(api, "speak", broken)
    client = api.app.test_client()
    body = client.post("/api/reason", data={"scene_id": perceive(client)["scene_id"],
                                            "question": "Is there a chair?"}).get_json()
    assert body["answer"].startswith("Yes") and body["audio_url"] is None


def test_failed_transcription_is_an_error_not_a_made_up_question(api, monkeypatch):
    def unclear(_):
        raise stt.SpeechRecognitionError("I couldn't understand the recording.")
    monkeypatch.setattr(api, "transcribe", unclear)
    client = api.app.test_client()
    reply = client.post("/api/reason", data={"scene_id": perceive(client)["scene_id"], "audio": (io.BytesIO(b"x"), "q")})
    assert reply.status_code == 422 and "couldn't understand" in reply.get_json()["error"]


@pytest.mark.parametrize("scene_id,status", [("", 400), ("../../../etc/passwd", 400), ("/etc/passwd", 400), ("0" * 32, 404)])
def test_scene_id_cannot_name_a_file(api, scene_id, status):
    reply = api.app.test_client().post("/api/reason", data={"scene_id": scene_id, "question": "x"})
    assert reply.status_code == status


def test_video_endpoint(api):
    clip = ROOT / "src/scene-graph/results/uploaded_temp.mp4"
    with open(clip, "rb") as f:
        body = api.app.test_client().post("/api/perceive_video", data={"video": (f, "clip.mp4")}).get_json()
    assert body["frames_processed"] == 16 and body["temporal_context"].startswith("0.0s: person_1 is visible")
    bad = api.app.test_client().post("/api/perceive_video", data={"video": (io.BytesIO(b"junk"), "clip.mp4")})
    assert bad.status_code == 400


@pytest.mark.parametrize("count", [0, 1])
def test_scenes_with_fewer_than_two_objects(api, monkeypatch, count):
    monkeypatch.setattr(FakeBuilder, "boxes", dict(list(FakeBuilder.boxes.items())[:count]))
    scene = perceive(api.app.test_client())
    assert [t["predicate"] for t in scene["raw_triplets"]] == ["exists_in"] * count


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
def test_browser_webm_is_converted_to_wav(tmp_path):
    webm, wav = tmp_path / "question", tmp_path / "out.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=1", "-c:a", "libopus",
                    "-f", "webm", str(webm)], check=True)
    stt.to_wav(str(webm), str(wav))
    with wave.open(str(wav)) as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 16000, 2)
    (tmp_path / "junk").write_bytes(b"not audio")
    with pytest.raises(stt.SpeechRecognitionError):
        stt.to_wav(str(tmp_path / "junk"), str(wav))


def test_no_secrets_in_tracked_source():
    files = subprocess.run(["git", "grep", "-lE", "AIza[0-9A-Za-z_-]{30,}"], cwd=ROOT, capture_output=True, text=True)
    assert files.stdout == ""
