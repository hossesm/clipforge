"""Local review UI backend (FastAPI). Binds to 127.0.0.1 by default; nothing leaves your machine."""
from __future__ import annotations

import queue
import threading
import traceback
import webbrowser
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from . import pipeline
from .config import detect_profile, list_profiles, load_config
from .utils import load_json, log

STATIC = Path(__file__).parent / "static"


class Jobs:
    """One worker thread: GPU jobs run one at a time, in order."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.active: dict[str, str] = {}
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, run_id: str, kind: str, fn) -> None:
        self.active[run_id] = kind
        self.q.put((run_id, fn))

    def _loop(self):
        while True:
            run_id, fn = self.q.get()
            try:
                fn()
            except Exception as e:
                log.error("Job %s failed: %s\n%s", run_id, e, traceback.format_exc())
            finally:
                self.active.pop(run_id, None)


def create_app(work_dir: Path) -> FastAPI:
    app = FastAPI(title="ClipForge")
    jobs = Jobs()
    work_dir.mkdir(parents=True, exist_ok=True)

    def get_run(run_id: str) -> pipeline.Run:
        d = (work_dir / run_id).resolve()
        if d.parent != work_dir.resolve() or not d.exists():
            raise HTTPException(404, "run not found")
        return pipeline.Run(d)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/profiles")
    def profiles():
        return {"profiles": list_profiles(), "detected": detect_profile()}

    @app.get("/api/runs")
    def runs():
        out = []
        for d in sorted(work_dir.iterdir(), key=lambda p: -p.stat().st_mtime):
            if not d.is_dir():
                continue
            r = pipeline.Run(d)
            st = load_json(r.p("status.json")) if r.p("status.json").exists() else {}
            title = load_json(r.p("source.json"))["title"] if r.p("source.json").exists() else d.name
            out.append({"id": d.name, "title": title, "status": st, "queued": jobs.active.get(d.name)})
        return {"runs": out}

    @app.post("/api/runs")
    def new_run(body: dict = Body(...)):
        source = (body.get("source") or "").strip().strip('"')
        if not source:
            raise HTTPException(400, "source required")
        ov: dict[str, Any] = body.get("overrides") or {}
        if body.get("target_minutes"):
            ov.setdefault("select", {})["target_duration"] = float(body["target_minutes"]) * 60
        cfg = load_config(body.get("profile") or None, None, ov)
        cfg.work_dir = str(work_dir)
        run_id = pipeline.run_id_for(source)
        r = pipeline.Run(work_dir / run_id)
        r.set_status("queued", 0, "waiting for worker")
        jobs.submit(run_id, "analyze", lambda: pipeline.analyze_video(
            source, cfg, chat_file=body.get("chat") or None, force=set(body.get("force") or []),
            run_dir=r.dir))
        return {"id": run_id}

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str):
        r = get_run(run_id)
        res: dict[str, Any] = {"id": run_id, "queued": jobs.active.get(run_id)}
        for key, fname in (("status", "status.json"), ("plan", "plan.json"), ("timeline", "timeline.json"),
                           ("result", "out/result.json")):
            res[key] = load_json(r.p(fname)) if r.p(fname).exists() else None
        if r.p("candidates.json").exists():
            res["candidates"] = load_json(r.p("candidates.json"))[:150]
        return res

    @app.put("/api/runs/{run_id}/plan")
    def save_plan(run_id: str, plan: dict = Body(...)):
        r = get_run(run_id)
        cur = r.plan()
        cur["clips"] = plan.get("clips", cur["clips"])
        if "render" in plan:
            cur["render"] = {**cur.get("render", {}), **plan["render"]}
        r.save_plan(cur)
        return {"ok": True}

    @app.post("/api/runs/{run_id}/reselect")
    def reselect(run_id: str, body: dict = Body(...)):
        return pipeline.reselect(get_run(run_id), body)

    @app.post("/api/runs/{run_id}/render")
    def render(run_id: str, body: dict = Body(default={})):
        r = get_run(run_id)
        r.set_status("queued", 0, "waiting for worker")
        jobs.submit(run_id, "render", lambda: pipeline.render_run(r, body or None))
        return {"ok": True}

    @app.get("/media/{run_id}/source")
    def source_media(run_id: str):
        r = get_run(run_id)
        return FileResponse(r.meta["video"])  # supports HTTP Range -> seeking works

    @app.get("/media/{run_id}/out/{path:path}")
    def out_media(run_id: str, path: str):
        r = get_run(run_id)
        p = (r.p("out") / path).resolve()
        if r.p("out").resolve() not in p.parents or not p.exists():
            raise HTTPException(404)
        return FileResponse(p)

    return app


def serve(work_dir: Path, host: str = "127.0.0.1", port: int = 8765, open_run: str | None = None) -> None:
    import uvicorn

    url = f"http://{host}:{port}/" + (f"#run={open_run}" if open_run else "")
    print(f"ClipForge UI: {url}")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(work_dir), host=host, port=port, log_level="warning")
