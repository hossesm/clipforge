"""Shot-cut detection, used to snap clip edges onto clean visual cuts.

Decoding a 10-hour video just to find cuts would take longer than everything else,
so by default we only look at short regions around the candidate clip edges."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

from .config import ScenesConfig
from .utils import log, run

PTS_RE = re.compile(r"pts_time:([0-9.]+)")


def _region_cuts(video: str, t0: float, t1: float, thr: float) -> list[float]:
    res = run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{t0:.2f}", "-t", f"{t1 - t0:.2f}", "-i", video,
               "-an", "-vf", f"scale=160:-2,select='gt(scene,{thr})',showinfo", "-f", "null", "-"], check=False)
    return [round(t0 + float(m.group(1)), 3) for m in PTS_RE.finditer(res.stderr)]


def detect_local(video: str, points: list[float], cfg: ScenesConfig, radius: float = 4.0) -> list[float]:
    """Find shot cuts within ±radius seconds of each point (merged into regions)."""
    if not points:
        return []
    pts = sorted(points)
    regions: list[list[float]] = []
    for p in pts:
        a, b = max(0.0, p - radius), p + radius
        if regions and a <= regions[-1][1]:
            regions[-1][1] = max(regions[-1][1], b)
        else:
            regions.append([a, b])
    # ffmpeg scene score is 0..1; map the PySceneDetect-style threshold (≈27) onto it
    thr = min(0.9, max(0.1, cfg.threshold / 90.0))
    with ThreadPoolExecutor(4) as ex:
        found = ex.map(lambda r: _region_cuts(video, r[0], r[1], thr), regions)
    cuts = sorted({c for lst in found for c in lst})
    log.info("Scenes: %d cuts in %d regions", len(cuts), len(regions))
    return cuts
