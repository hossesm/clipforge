"""Turn all signals into scored candidate clips, snap cut points, and pick the final set."""
from __future__ import annotations

import bisect
from typing import Any

import numpy as np

from .config import FusionConfig, SelectConfig

HOP = 0.5


# ---------------------------------------------------------------- signal timeline
def build_timeline(duration: float, loud: dict | None, events_curve: np.ndarray | None,
                   chat: np.ndarray | None) -> dict[str, np.ndarray]:
    n = int(duration / HOP) + 1

    def fit(a):
        if a is None or len(a) == 0:
            return None
        a = np.asarray(a, dtype=float)
        return a[:n] if len(a) >= n else np.pad(a, (0, n - len(a)))

    return {"loud": fit(loud["excite"]) if loud else None,
            "events": fit(events_curve), "chat": fit(chat)}


def _span_stat(curve: np.ndarray | None, t0: float, t1: float) -> float | None:
    if curve is None:
        return None
    a, b = int(t0 / HOP), max(int(t0 / HOP) + 1, int(t1 / HOP) + 1)
    seg = curve[a:b]
    if seg.size == 0:
        return 0.0
    # mix of peak and sustained level
    return float(0.6 * seg.max() + 0.4 * np.percentile(seg, 75))


# ---------------------------------------------------------------- candidates from signal peaks
def combined_signal(tl: dict[str, np.ndarray], fusion: FusionConfig) -> np.ndarray | None:
    parts, ws = [], []
    for key, w in (("events", fusion.w_audio_events), ("loud", fusion.w_loudness), ("chat", fusion.w_chat)):
        if tl.get(key) is not None:
            parts.append(tl[key])
            ws.append(w)
    if not parts:
        return None
    return sum(p * w for p, w in zip(parts, ws)) / sum(ws)


def signal_candidates(tl: dict[str, np.ndarray], fusion: FusionConfig, duration: float,
                      max_n: int = 60, min_sep: float = 30.0, thr: float = 0.45) -> list[dict]:
    """Moments the transcript may miss (silent gameplay, music, pure reactions)."""
    comb = combined_signal(tl, fusion)
    if comb is None:
        return []
    k = np.ones(int(4 / HOP)) / int(4 / HOP)
    comb = np.convolve(comb, k, mode="same")
    order = np.argsort(-comb)
    taken: list[float] = []
    out = []
    for idx in order:
        v = comb[idx]
        if v < thr or len(out) >= max_n:
            break
        t = idx * HOP
        if any(abs(t - x) < min_sep for x in taken):
            continue
        taken.append(t)
        # reactions come *after* the cause: keep more lead-in than tail
        out.append({"start": max(0.0, t - 14.0), "end": min(duration, t + 6.0),
                    "category": "hype", "llm_score": None, "title": "", "reason": "signal peak",
                    "source": "signals", "peak": float(v)})
    return out


# ---------------------------------------------------------------- boundary snapping
def snap(start: float, end: float, sentences: list[dict], scene_cuts: list[float], duration: float,
         sel: SelectConfig) -> tuple[float, float]:
    """Move cut points to natural edges: sentence starts/ends, else scene cuts.
    Never cut inside a word."""
    starts = [s["start"] for s in sentences]
    ends = [s["end"] for s in sentences]
    s, e = start, end

    # start: beginning of the sentence that is active at `start` (or the next one if in silence)
    if sentences:
        i = bisect.bisect_right(starts, s) - 1
        if i >= 0 and ends[i] > s:          # inside sentence i -> go back to its start
            s = starts[i]
        elif i + 1 < len(starts) and starts[i + 1] - s < 2.0:
            s = starts[i + 1]
    # if a scene cut is right before the start, prefer it (clean visual entry)
    if scene_cuts:
        j = bisect.bisect_right(scene_cuts, s) - 1
        if j >= 0 and 0 <= s - scene_cuts[j] <= 1.5 and not _inside(scene_cuts[j], sentences):
            s = scene_cuts[j]

    # end: end of the sentence active at `end`
    if sentences:
        i = bisect.bisect_left(ends, e)
        if i < len(ends) and starts[i] < e:
            e = ends[i]
    if scene_cuts:
        j = bisect.bisect_left(scene_cuts, e)
        if j < len(scene_cuts) and 0 <= scene_cuts[j] - e <= 1.5 and not _inside(scene_cuts[j], sentences):
            e = scene_cuts[j]

    s = max(0.0, s - sel.pad_before * 0.5)
    e = min(duration, e + sel.pad_after)
    if e - s > sel.max_clip:                 # too long: keep the end (payoff), trim the start
        s2 = e - sel.max_clip
        if sentences:
            k = bisect.bisect_left(starts, s2)
            if k < len(starts) and starts[k] < e - sel.min_clip:
                s2 = starts[k]
        s = s2
    if e - s < sel.min_clip:                 # too short: widen around the centre
        c = (s + e) / 2
        s, e = max(0.0, c - sel.min_clip / 2), min(duration, c + sel.min_clip / 2)
    return round(s, 2), round(e, 2)


def _inside(t: float, sentences: list[dict]) -> bool:
    starts = [s["start"] for s in sentences]
    i = bisect.bisect_right(starts, t) - 1
    return i >= 0 and sentences[i]["end"] > t + 0.05


# ---------------------------------------------------------------- scoring
def pre_score(c: dict, tl: dict[str, np.ndarray], fusion: FusionConfig) -> dict[str, Any]:
    """Score without vision. Weights of missing signals are redistributed."""
    comps: dict[str, tuple[float, float]] = {}
    if c.get("llm_score") is not None:
        comps["llm"] = ((c["llm_score"] - 1) / 9.0, fusion.w_llm)
    for key, w in (("events", fusion.w_audio_events), ("loud", fusion.w_loudness), ("chat", fusion.w_chat)):
        v = _span_stat(tl.get(key), c["start"], c["end"])
        if v is not None:
            comps[key] = (v, w)
    return comps


def combine(comps: dict[str, tuple[float, float]], has_llm_track: bool, fusion: FusionConfig,
            category: str) -> float:
    if not comps:
        return 0.0
    # signal-only candidates in a video that *has* speech get an implicit LLM score of 0.3
    if "llm" not in comps and has_llm_track:
        comps = {**comps, "llm": (0.3, fusion.w_llm * 0.5)}
    tot_w = sum(w for _, w in comps.values())
    score = sum(v * w for v, w in comps.values()) / tot_w
    # strong secondary signals can only lift, never sink, a great LLM pick
    if "llm" in comps:
        score = max(score, comps["llm"][0] * 0.85)
    return float(min(1.0, score * fusion.category_boost.get(category, 1.0)))


# ---------------------------------------------------------------- selection
def resolve_auto(sel: SelectConfig, duration: float) -> SelectConfig:
    """target_duration < 0 -> ~1.5 % of the video (3-20 min); max_clips <= 0 -> target / 20 s."""
    if sel.target_duration < 0:
        sel.target_duration = float(min(1200, max(180, duration * 0.015)))
    if sel.max_clips <= 0:
        sel.max_clips = int(max(10, (sel.target_duration or duration * 0.015) / 20))
    return sel


def select(cands: list[dict], sel: SelectConfig) -> list[dict]:
    pool = sorted([c for c in cands if c["score"] >= sel.min_score], key=lambda c: -c["score"])
    chosen: list[dict] = []
    total = 0.0
    cat_count: dict[str, int] = {}
    while pool:
        # diversity: every already-chosen clip of the same category costs 6 %
        pool.sort(key=lambda c: -(c["score"] * (0.94 ** cat_count.get(c["category"], 0))))
        c = pool.pop(0)
        if any(min(c["end"], k["end"]) - max(c["start"], k["start"]) > -sel.min_gap for k in chosen):
            # overlaps / touches an already chosen clip: merge if the result stays short
            k = next(k for k in chosen if min(c["end"], k["end"]) - max(c["start"], k["start"]) > -sel.min_gap)
            ns, ne = min(k["start"], c["start"]), max(k["end"], c["end"])
            if ne - ns <= sel.max_clip and ne - ns - (k["end"] - k["start"]) < 25:
                total += (ne - ns) - (k["end"] - k["start"])
                k["start"], k["end"] = ns, ne
                k["merged"] = k.get("merged", []) + [c["id"]]
            continue
        dur = c["end"] - c["start"]
        if sel.target_duration > 0 and total + dur > sel.target_duration * 1.05 and chosen:
            continue
        chosen.append(dict(c))
        total += dur
        cat_count[c["category"]] = cat_count.get(c["category"], 0) + 1
        if sel.max_clips > 0 and len(chosen) >= sel.max_clips:
            break
    if sel.chronological:
        chosen.sort(key=lambda c: c["start"])
    for i, c in enumerate(chosen):
        c["order"] = i
        c["enabled"] = True
    return chosen
