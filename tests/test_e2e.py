"""End-to-end on a synthetic video with a fake ASR + fake Ollama (no model downloads)."""
import subprocess
import sys
from pathlib import Path

import pytest

from clipforge import pipeline, transcribe
from clipforge.config import load_config
from clipforge.utils import media_info

from .fake_ollama import Handler, start

FIX = Path(__file__).parent / "fixtures" / "sample.mp4"

LINES = [(i * 6.0, f"This is filler sentence number {i}.") for i in range(30)]
LINES[5] = (30.0, "So here comes the joke everyone waited for!")
LINES[10] = (60.0, "Oh no what was that, I scream loudly!")


def fake_transcribe(wav, cfg, duration, progress, **kw):
    segs = []
    for t, text in LINES:
        ws = [{"start": t + k * 0.35, "end": t + k * 0.35 + 0.3, "word": " " + w, "p": 0.9}
              for k, w in enumerate(text.split())]
        segs.append({"start": t, "end": ws[-1]["end"], "text": text, "words": ws})
    return {"language": "en", "segments": segs}


@pytest.fixture(scope="module")
def video():
    if not FIX.exists():
        FIX.parent.mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(Path(__file__).parent / "make_fixture.py"), str(FIX)], check=True)
    return str(FIX)


def test_full_pipeline(video, tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)
    srv, url = start()
    cfg = load_config("gpu-12gb", None, {
        "work_dir": str(tmp_path), "llm": {"host": url, "model": "fake"},
        "audio": {"events": False}, "select": {"target_duration": 60, "min_score": 0.2},
        "render": {"video_codec": "libx264", "preset": "ultrafast", "transition": "fade",
                   "burn_subtitles": True},
    })
    run = pipeline.analyze_video(video, cfg)
    plan = run.plan()
    titles = [c["title"] for c in plan["clips"]]
    assert "The joke" in titles and "Scream" in titles
    joke = next(c for c in plan["clips"] if c["title"] == "The joke")
    # snapped to sentence starts/ends (line 4 starts at 24s, line 5 ends ~32.8s)
    assert 23.0 <= joke["start"] <= 24.0 and joke["end"] >= 32.5
    assert any(b["messages"][-1].get("images") for b in Handler.calls), "vision stage should send frames"

    res = pipeline.render_run(run)
    reel = media_info(res["reel"])
    total = sum(c["end"] - c["start"] for c in plan["clips"])
    n = len(plan["clips"])
    assert abs(reel["duration"] - (total - (n - 1) * cfg.render.transition_duration)) < 1.5
    assert len(res["clips"]) == n
    assert (run.dir / "out" / "highlights.md").exists()

    # edit the plan (drop one clip, reorder) and re-render without transitions + vertical
    plan["clips"] = list(reversed(plan["clips"]))[: max(1, n - 1)]
    for i, c in enumerate(plan["clips"]):
        c["order"] = i
    run.save_plan(plan)
    res2 = pipeline.render_run(run, {"transition": "none", "vertical": "blur"})
    info = media_info(res2["reel"])
    assert (info["width"], info["height"]) == (1080, 1920)
    srv.shutdown()


def test_server_api(video, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from clipforge.server import create_app

    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)
    srv, url = start()
    c = TestClient(create_app(tmp_path))
    assert c.get("/").status_code == 200
    r = c.post("/api/runs", json={"source": video, "target_minutes": 1,
                                  "overrides": {"llm": {"host": url, "model": "fake"}, "audio": {"events": False},
                                                "vision": {"enabled": False}}})
    rid = r.json()["id"]
    import time
    for _ in range(120):
        d = c.get(f"/api/runs/{rid}").json()
        if d["status"] and d["status"]["state"] in ("ready", "error"):
            break
        time.sleep(0.5)
    assert d["status"]["state"] == "ready", d["status"]
    assert d["plan"]["clips"]
    rng = c.get(f"/media/{rid}/source", headers={"Range": "bytes=0-99"})
    assert rng.status_code == 206 and len(rng.content) == 100
    p = c.post(f"/api/runs/{rid}/reselect", json={"target_duration": 20}).json()
    assert sum(x["end"] - x["start"] for x in p["clips"]) <= 40
    assert c.get(f"/media/{rid}/out/../../etc").status_code == 404
    srv.shutdown()
