"""Shared helpers: logging, ffmpeg/ffprobe wrappers, json cache, device detection."""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("clipforge")

ProgressFn = Callable[[str, float, str], None]  # (stage, fraction 0..1, message)


def noop_progress(stage: str, frac: float, msg: str = "") -> None:
    pass


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )


@contextmanager
def timed(label: str):
    t = time.time()
    log.info("▶ %s", label)
    yield
    log.info("✓ %s (%.1fs)", label, time.time() - t)


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"'{name}' not found on PATH. Install it first (see README).")
    return path


def run(cmd: list[str], check: bool = True, quiet: bool = True) -> subprocess.CompletedProcess:
    log.debug("$ %s", " ".join(map(str, cmd)))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        tail = "\n".join(res.stderr.strip().splitlines()[-15:])
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd[0]} ...\n{tail}")
    return res


def ffprobe(path: str | Path) -> dict[str, Any]:
    res = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
               "-show_streams", str(path)])
    return json.loads(res.stdout)


def media_info(path: str | Path) -> dict[str, Any]:
    info = ffprobe(path)
    v = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    a = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)
    fps = 30.0
    if v and v.get("avg_frame_rate", "0/0") != "0/0":
        n, d = v["avg_frame_rate"].split("/")
        fps = float(n) / float(d) if float(d) else 30.0
    return {
        "duration": float(info["format"].get("duration", 0.0)),
        "has_video": v is not None,
        "has_audio": a is not None,
        "width": int(v["width"]) if v else 0,
        "height": int(v["height"]) if v else 0,
        "fps": fps,
        "audio_rate": int(a.get("sample_rate", 48000)) if a else 0,
    }


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    tmp.replace(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def cached(path: Path, fn: Callable[[], Any], force: bool = False) -> Any:
    """Run fn() once and persist its JSON result; later runs reuse it."""
    if path.exists() and not force:
        log.info("  (cached) %s", path.name)
        return load_json(path)
    data = fn()
    save_json(path, data)
    return data


def torch_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def has_cuda() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def fmt_ts(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def slugify(s: str, n: int = 40) -> str:
    keep = "".join(c if c.isalnum() else "-" for c in s.lower())
    while "--" in keep:
        keep = keep.replace("--", "-")
    return keep.strip("-")[:n] or "clip"
