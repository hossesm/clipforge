"""End-to-end orchestration. Every stage caches its output in the run directory, so
re-running (e.g. with a different LLM or selection settings) only redoes what changed."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import analyze, audio, chat as chatmod, fusion, ingest, render, scenes, transcribe, vision
from .config import Config, config_from_dict
from .utils import ProgressFn, cached, load_json, log, noop_progress, save_json, slugify, timed


def run_id_for(source: str) -> str:
    h = hashlib.sha1(source.encode()).hexdigest()[:8]
    name = source.rstrip("/").split("/")[-1].split("?")[0].split("=")[-1]
    return f"{slugify(Path(name).stem, 30)}-{h}"


class Run:
    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    def p(self, name: str) -> Path:
        return self.dir / name

    @property
    def meta(self) -> dict:
        return load_json(self.p("source.json"))

    def config(self) -> Config:
        return config_from_dict(load_json(self.p("config.json")))

    def plan(self) -> dict:
        return load_json(self.p("plan.json"))

    def save_plan(self, plan: dict) -> None:
        save_json(self.p("plan.json"), plan)

    def words(self) -> list[dict]:
        if not self.p("transcript.json").exists():
            return []
        return [w for s in load_json(self.p("transcript.json"))["segments"] for w in s["words"]]

    def set_status(self, stage: str, frac: float, msg: str = "", state: str = "running") -> None:
        save_json(self.p("status.json"), {"stage": stage, "progress": round(frac, 3), "message": msg,
                                          "state": state, "updated": time.time()})


def analyze_video(source: str, cfg: Config, chat_file: str | None = None, force: set[str] | None = None,
                  progress: ProgressFn | None = None, run_dir: Path | None = None,
                  cookies_from_browser: str | None = None) -> Run:
    force = force or set()
    run = Run(run_dir or Path(cfg.work_dir) / run_id_for(source))
    save_json(run.p("config.json"), cfg.to_dict())

    def prog(stage: str, frac: float, msg: str = "") -> None:
        run.set_status(stage, frac, msg)
        if progress:
            progress(stage, frac, msg)

    try:
        return _analyze(run, source, cfg, chat_file, force, prog, cookies_from_browser)
    except Exception as e:
        run.set_status("error", 0, str(e), state="error")
        raise


def _analyze(run: Run, source: str, cfg: Config, chat_file, force, prog, cookies) -> Run:
    prog("ingest", 0, "getting video")
    with timed("ingest"):
        meta = cached(run.p("source.json"),
                      lambda: ingest.prepare_source(source, run.dir, chat_file, max_height=cfg.ingest.max_height,
                                                    want_chat=cfg.chat.enabled,
                                                    cookies_from_browser=cookies),
                      force="ingest" in force or bool(chat_file))
    dur = meta["duration"]
    log.info("Source: %s (%.1f min, %dx%d)", meta["title"], dur / 60, meta["width"], meta["height"])

    wav = None
    if meta["has_audio"]:
        wav = str(ingest.extract_audio(meta["video"], run.p("audio16k.wav")))

    # --- transcript -------------------------------------------------------
    sentences: list[dict] = []
    if wav:
        prog("transcribe", 0, "loading ASR model")
        with timed("transcribe"):
            tp = run.p("transcript.json")
            tr = load_json(tp) if tp.exists() and "transcribe" not in force else None
            if not tr or tr.get("model") != cfg.asr.model:
                tr = transcribe.transcribe(wav, cfg.asr, dur, prog, cache_dir=run.p("asr_chunks"))
                tr["model"] = cfg.asr.model
                save_json(tp, tr)
        sentences = transcribe.to_sentences(tr)
        save_json(run.p("sentences.json"), sentences)
        log.info("Transcript: %d sentences, language=%s", len(sentences), tr.get("language"))

    # --- audio signals ----------------------------------------------------
    loud = ev = None
    if wav and cfg.audio.loudness:
        prog("audio", 0, "loudness")
        loud = cached(run.p("loudness.json"), lambda: audio.loudness_curve(wav), force="audio" in force)
    if wav and cfg.audio.events:
        prog("audio_events", 0, "sound events")
        with timed("audio events"):
            ev_path = run.p("audio_events.json")
            if ev_path.exists() and "audio" not in force:
                ev = load_json(ev_path)
            else:
                ev = audio.audio_events(wav, cfg.audio, prog)
                if ev:
                    save_json(ev_path, ev)
    ev_curve, ev_tags = audio.events_to_curve(ev, dur, fusion.HOP)

    # --- chat --------------------------------------------------------------
    chat_c = None
    if cfg.chat.enabled and meta.get("chat"):
        msgs = chatmod.parse_chat(meta["chat"])
        if msgs:
            chat_c = chatmod.chat_curve(msgs, dur, fusion.HOP)

    tl = fusion.build_timeline(dur, loud, ev_curve if ev else None, chat_c)
    save_json(run.p("timeline.json"), {
        "hop": fusion.HOP,
        **{k: (np.round(v[:: 4], 3).tolist() if v is not None else None) for k, v in tl.items()},
        "decimate": 4,
    })

    # --- LLM over transcript ----------------------------------------------
    moments: list[dict] = []
    if cfg.llm.enabled and sentences:
        prog("llm", 0, f"reading transcript with {cfg.llm.model}")
        with timed("LLM moment finding"):
            key = f"llm_moments-{slugify(cfg.llm.model)}.json"
            ck = run.p(key.replace("llm_moments", "llm_windows"))
            if "llm" in force:
                ck.unlink(missing_ok=True)
            moments = cached(run.p(key), lambda: analyze.find_moments(
                sentences, cfg.llm, cfg.fusion, meta["title"], fusion.HOP, ev_tags, chat_c, prog,
                checkpoint=ck, signal=fusion.combined_signal(tl, cfg.fusion)), force="llm" in force)
    hours = dur / 3600
    sig = fusion.signal_candidates(tl, cfg.fusion, dur, max_n=int(60 + 15 * hours))

    # --- auto sizing for long videos -----------------------------------------
    fusion.resolve_auto(cfg.select, dur)
    vis_n = int(min(150, max(cfg.vision.max_candidates, cfg.vision.max_candidates + 5 * hours,
                             2 * cfg.select.max_clips)))

    # --- candidate list -----------------------------------------------------
    raw = moments + sig
    # --- scene cuts, only around the candidate edges (fast even for 10+ h) ---
    cuts: list[float] = []
    if cfg.scenes.enabled and meta["has_video"] and raw:
        prog("scenes", 0, "shot cuts near candidates")
        with timed("scene detection"):
            pts = []
            for c in raw:
                s0, e0 = fusion.snap(c["start"] - cfg.select.pad_before, c["end"], sentences, [], dur, cfg.select)
                pts += [s0, e0]
            sc_path = run.p("scenes.json")
            known = load_json(sc_path) if sc_path.exists() and "scenes" not in force else {"points": [], "cuts": []}
            seen = set(round(p, 1) for p in known["points"])
            todo = [p for p in pts if round(p, 1) not in seen]
            new = scenes.detect_local(meta["video"], todo, cfg.scenes) if todo else []
            known = {"points": known["points"] + todo, "cuts": sorted(set(known["cuts"]) | set(new))}
            save_json(sc_path, known)
            cuts = known["cuts"]

    cands = []
    for i, c in enumerate(raw):
        s, e = fusion.snap(c["start"] - cfg.select.pad_before, c["end"], sentences, cuts, dur, cfg.select)
        a, b = int(s / fusion.HOP), int(e / fusion.HOP) + 1
        tags = sorted({t for fr in ev_tags[a:b] for t in fr})
        c = {**c, "id": f"c{i:03d}", "start": s, "end": e, "audio_tags": tags}
        comps = fusion.pre_score(c, tl, cfg.fusion)
        c["components"] = {k: round(v, 3) for k, (v, _) in comps.items()}
        c["pre_score"] = fusion.combine(comps, bool(moments), cfg.fusion, c["category"])
        cands.append(c)
    cands = _drop_dupes(cands)

    # --- vision re-check ----------------------------------------------------
    if cfg.vision.enabled and meta["has_video"] and cands:
        prog("vision", 0, "looking at candidate clips")
        with timed("vision"):
            vkey = f"vision-{slugify(cfg.vision.model or cfg.llm.model)}.json"
            vis_path = run.p(vkey)
            vis = load_json(vis_path) if vis_path.exists() and "vision" not in force else {}
            top = sorted(cands, key=lambda c: -c["pre_score"])[:vis_n]
            todo = [c for c in top if c["id"] not in vis]
            if todo:
                cfg.vision.max_candidates = vis_n
                vis.update(vision.score_candidates(meta["video"], todo, sentences, cfg.vision, cfg.llm,
                                                   cfg.fusion, run.p("frames"), prog))
                save_json(vis_path, vis)
        for c in cands:
            v = vis.get(c["id"])
            if v:
                c["components"]["vision"] = round((v["visual_score"] - 1) / 9, 3)
                c["what_happens"] = v.get("what_happens", "")
                if not c.get("title") and v.get("title"):
                    c["title"] = v["title"]
                if c["source"] == "signals" and v.get("category"):
                    c["category"] = v["category"]

    for c in cands:
        comps = fusion.pre_score(c, tl, cfg.fusion)
        if "vision" in c["components"]:
            comps["vision"] = (c["components"]["vision"], cfg.fusion.w_vision)
        c["score"] = round(fusion.combine(comps, bool(moments), cfg.fusion, c["category"]), 4)
        c["title"] = c.get("title") or f"Moment at {int(c['start'] // 60)}:{int(c['start'] % 60):02d}"

    cands.sort(key=lambda c: -c["score"])
    save_json(run.p("candidates.json"), cands)
    chosen = fusion.select(cands, cfg.select)
    save_json(run.p("plan.json"), {"source": meta["video"], "title": meta["title"], "duration": dur,
                                   "clips": chosen, "render": cfg.render.__dict__})
    log.info("Selected %d clips, %.1f min total", len(chosen), sum(c["end"] - c["start"] for c in chosen) / 60)
    run.set_status("ready", 1.0, f"{len(chosen)} clips selected", state="ready")
    return run


def _drop_dupes(cands: list[dict]) -> list[dict]:
    out: list[dict] = []
    for c in sorted(cands, key=lambda c: -c["pre_score"]):
        if any(min(c["end"], k["end"]) - max(c["start"], k["start"]) > 0.6 * (c["end"] - c["start"]) for k in out):
            continue
        out.append(c)
    return out


def reselect(run: Run, overrides: dict[str, Any]) -> dict:
    """Re-pick clips from cached candidates with new selection settings (instant)."""
    cfg = run.config()
    for k, v in overrides.items():
        setattr(cfg.select, k, v)
    cands = load_json(run.p("candidates.json"))
    plan = run.plan()
    fusion.resolve_auto(cfg.select, plan["duration"])
    plan["clips"] = fusion.select(cands, cfg.select)
    run.save_plan(plan)
    return plan


def render_run(run: Run, render_overrides: dict[str, Any] | None = None,
               progress: ProgressFn | None = None) -> dict:
    cfg = run.config()
    plan = run.plan()
    for k, v in {**plan.get("render", {}), **(render_overrides or {})}.items():
        if hasattr(cfg.render, k):
            setattr(cfg.render, k, v)

    def prog(stage, frac, msg=""):
        run.set_status(stage, frac, msg)
        if progress:
            progress(stage, frac, msg)

    with timed("render"):
        res = render.render_all(plan["source"], plan["clips"], run.p("out"), cfg.render, run.words(), prog)
    _write_exports(run, plan)
    save_json(run.p("out/result.json"), res)
    run.set_status("done", 1.0, "rendered", state="done")
    return res


def _write_exports(run: Run, plan: dict) -> None:
    """Chapters/EDL-ish summary so the user can see why each clip was chosen."""
    lines = [f"# Highlights: {plan['title']}", ""]
    t = 0.0
    for c in sorted([c for c in plan["clips"] if c.get("enabled", True)], key=lambda c: c.get("order", 0)):
        d = c["end"] - c["start"]
        lines.append(f"- [{int(t // 60)}:{int(t % 60):02d}] **{c['title']}** ({c['category']}, score "
                     f"{c['score']:.2f}) source {int(c['start'] // 60)}:{int(c['start'] % 60):02d}"
                     f"-{int(c['end'] // 60)}:{int(c['end'] % 60):02d}. {c.get('reason', '')}")
        t += d
    (run.p("out")).mkdir(exist_ok=True)
    run.p("out/highlights.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
