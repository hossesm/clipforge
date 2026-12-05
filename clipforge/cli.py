"""Command line: `clipforge run <file-or-url>`, `clipforge ui`, `clipforge render <run>`, `clipforge doctor`."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .config import list_profiles, load_config, set_dotted
from .utils import fmt_ts, setup_logging


def _overrides(pairs: list[str]) -> dict:
    d: dict = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--set expects key=value, got {p}")
        k, v = p.split("=", 1)
        set_dotted(d, k, v)
    return d


def _progress(stage: str, frac: float, msg: str) -> None:
    bar = "#" * int(frac * 20)
    sys.stderr.write(f"\r  {stage:<13} [{bar:<20}] {frac * 100:5.1f}% {msg[:40]:<40}")
    sys.stderr.flush()
    if frac >= 1:
        sys.stderr.write("\n")


def cmd_run(a) -> None:
    from . import pipeline

    ov = _overrides(a.set)
    if a.target is not None:
        ov.setdefault("select", {})["target_duration"] = a.target * 60
    if a.vertical:
        ov.setdefault("render", {})["vertical"] = a.vertical
    if a.subs:
        ov.setdefault("render", {})["burn_subtitles"] = True
    if a.no_vision:
        ov.setdefault("vision", {})["enabled"] = False
    if a.max_height:
        ov.setdefault("ingest", {})["max_height"] = a.max_height
    if a.language:
        ov.setdefault("asr", {})["language"] = a.language
    cfg = load_config(a.profile, a.config, ov)
    run = pipeline.analyze_video(a.source, cfg, chat_file=a.chat, force=set(a.force or []),
                                 progress=_progress, cookies_from_browser=a.cookies_from_browser)
    plan = run.plan()
    print(f"\nRun folder: {run.dir}")
    print(f"Selected {len(plan['clips'])} clips:")
    for c in plan["clips"]:
        print(f"  {fmt_ts(c['start']):>8} - {fmt_ts(c['end']):<8} {c['score']:.2f} [{c['category']}] {c['title']}")
    if a.review:
        from .server import serve
        serve(Path(cfg.work_dir), a.host, a.port, open_run=run.dir.name)
        return
    res = pipeline.render_run(run, progress=_progress)
    print(f"\nHighlight reel: {res['reel']}\nClips folder:   {Path(res['clips'][0]).parent if res['clips'] else '-'}")


def cmd_render(a) -> None:
    from . import pipeline

    run = pipeline.Run(Path(a.run))
    res = pipeline.render_run(run, _overrides(a.set).get("render"), progress=_progress)
    print(f"Highlight reel: {res['reel']}")


def cmd_ui(a) -> None:
    from .server import serve
    serve(Path(a.work_dir), a.host, a.port)


def cmd_doctor(a) -> None:
    from .llm import Ollama
    from .utils import has_cuda, torch_device

    ok = True
    for b in ("ffmpeg", "ffprobe"):
        print(f"{b:<10} {'OK ' + shutil.which(b) if shutil.which(b) else 'MISSING'}")
        ok &= bool(shutil.which(b))
    print(f"{'CUDA':<10} {'yes (faster-whisper)' if has_cuda() else 'no'}")
    print(f"{'torch':<10} {torch_device()}")
    from .config import detect_profile
    print(f"{'profile':<10} {a.profile or detect_profile()}{'' if a.profile else ' (auto-detected)'}")
    cfg = load_config(a.profile)
    o = Ollama(cfg.llm.host)
    if o.available():
        print(f"{'ollama':<10} OK at {cfg.llm.host}")
        for m in {cfg.llm.model, cfg.vision.model or cfg.llm.model}:
            print(f"  {m:<20} {'installed' if o.has_model(m) else 'not pulled yet (auto-pulled on first run)'}")
    else:
        ok = False
        print(f"{'ollama':<10} NOT RUNNING at {cfg.llm.host} (install from ollama.com and run `ollama serve`)")
    try:
        import transformers  # noqa: F401
        print(f"{'audio ev.':<10} OK")
    except ImportError:
        print(f"{'audio ev.':<10} not installed (pip install -e '.[audio]') - optional")
    from .render import pick_encoder
    from .config import RenderConfig
    print(f"{'encoder':<10} {pick_encoder(RenderConfig())}")
    print("\nAll good." if ok else "\nFix the items above, then run again.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="clipforge", description="Offline AI highlight extractor")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="analyse a video/URL and render highlights")
    r.add_argument("source", help="video file path or URL (YouTube, Twitch VOD, Kick, ... anything yt-dlp supports)")
    r.add_argument("-p", "--profile", choices=list_profiles(), help="hardware profile")
    r.add_argument("-c", "--config", help="YAML config file")
    r.add_argument("--chat", help="chat log file (TwitchDownloader JSON, chat-downloader JSON, CSV)")
    r.add_argument("-t", "--target", type=float, help="target reel length in minutes (default: auto, ~1.5%% of the video)")
    r.add_argument("--max-height", type=int, help="download resolution cap for URLs, e.g. 720")
    r.add_argument("--vertical", nargs="?", const="crop", choices=["crop", "blur"], help="9:16 output")
    r.add_argument("--subs", action="store_true", help="burn in captions")
    r.add_argument("--language", help="force spoken language code (e.g. en, fa)")
    r.add_argument("--no-vision", action="store_true")
    r.add_argument("--review", action="store_true", help="open the review UI instead of rendering right away")
    r.add_argument("--force", nargs="*", choices=["ingest", "transcribe", "audio", "scenes", "llm", "vision"],
                   help="redo these cached stages")
    r.add_argument("--cookies-from-browser", help="e.g. chrome/firefox, for members-only or age-gated videos")
    r.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override any config key, e.g. llm.model=qwen3.5:27b")
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=8765)
    r.set_defaults(fn=cmd_run)

    rr = sub.add_parser("render", help="(re)render a run folder after editing its plan")
    rr.add_argument("run")
    rr.add_argument("--set", nargs="*", metavar="KEY=VALUE")
    rr.set_defaults(fn=cmd_render)

    u = sub.add_parser("ui", help="start the local review/edit web UI")
    u.add_argument("--work-dir", default="runs")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=8765)
    u.set_defaults(fn=cmd_ui)

    d = sub.add_parser("doctor", help="check that ffmpeg, GPU, Ollama and models are ready")
    d.add_argument("-p", "--profile", choices=list_profiles())
    d.set_defaults(fn=cmd_doctor)

    a = ap.parse_args(argv)
    setup_logging(a.verbose)
    a.fn(a)


if __name__ == "__main__":
    main()
