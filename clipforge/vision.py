"""Visual re-check of candidate clips with a local vision-language model (via Ollama)."""
from __future__ import annotations

from pathlib import Path

from .config import FusionConfig, LLMConfig, VisionConfig
from .llm import Ollama
from .utils import ProgressFn, log, noop_progress, run

SYSTEM = """You are a video editor judging whether a short clip from a long video is a great highlight.
You get a few frames sampled in order from the clip and what is being said.
Judge what you SEE: action, reactions/facial expressions, on-screen events (wins, deaths, scares, chaos), visual weirdness or spectacle.
visual_score 1-10: how strong the clip is visually as a highlight (talking head with nothing happening = 2-3; big visible reaction or event = 7-10).
Also give the best category and a better short title if you can (max 8 words, same language as the speech)."""


def _schema(categories: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "visual_score": {"type": "integer", "minimum": 1, "maximum": 10},
            "category": {"type": "string", "enum": categories},
            "title": {"type": "string"},
            "what_happens": {"type": "string"},
        },
        "required": ["visual_score", "category", "title", "what_happens"],
    }


def extract_frames(video: str, start: float, end: float, n: int, width: int, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    dur = max(0.1, end - start)
    for k in range(n):
        t = start + dur * (k + 0.5) / n
        p = out_dir / f"f{k}.jpg"
        if not p.exists():
            run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1",
                 "-vf", f"scale={width}:-2", "-q:v", "4", str(p)], check=False)
        if p.exists():
            paths.append(p)
    return paths


def score_candidates(video: str, candidates: list[dict], sentences: list[dict], vcfg: VisionConfig,
                     lcfg: LLMConfig, fusion: FusionConfig, frames_dir: Path,
                     progress: ProgressFn = noop_progress) -> dict[str, dict]:
    model = vcfg.model or lcfg.model
    client = Ollama(lcfg.host, lcfg.timeout)
    if not client.available():
        log.warning("Ollama not reachable; skipping visual scoring")
        return {}
    client.ensure_model(model)
    todo = sorted(candidates, key=lambda c: -c["pre_score"])[: vcfg.max_candidates]
    log.info("Vision: checking %d candidates with %s", len(todo), model)
    schema = _schema(fusion.categories)
    out: dict[str, dict] = {}
    for i, c in enumerate(todo):
        frames = extract_frames(video, c["start"], c["end"], vcfg.frames_per_clip, vcfg.frame_width,
                                frames_dir / c["id"])
        if not frames:
            continue
        speech = " ".join(s["text"] for s in sentences if s["end"] > c["start"] and s["start"] < c["end"])
        user = (f"Clip length {c['end'] - c['start']:.0f}s. Draft title: {c.get('title') or '-'}\n"
                f"Speech: {speech[:1500] or '(no speech)'}\n"
                f"Audio cues: {', '.join(c.get('audio_tags', [])) or 'none'}")
        try:
            r = client.chat_json(model, SYSTEM, user, schema, images=frames, temperature=0.1,
                                 num_ctx=8192, think=False)
            out[c["id"]] = {"visual_score": int(r["visual_score"]), "category": r.get("category"),
                            "title": r.get("title", "").strip()[:80],
                            "what_happens": r.get("what_happens", "").strip()[:300]}
        except Exception as e:
            log.warning("Vision failed for %s: %s", c["id"], e)
        progress("vision", (i + 1) / len(todo), f"{i + 1}/{len(todo)}")
    return out
