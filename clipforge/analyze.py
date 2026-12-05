"""LLM pass over the transcript: find candidate highlight moments window by window."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import FusionConfig, LLMConfig
from .llm import Ollama
from .utils import ProgressFn, fmt_ts, load_json, log, noop_progress, save_json

CATEGORY_HELP = {
    "funny": "jokes, banter, comedic timing, someone cracking up, absurd fails",
    "bizarre": "weird, unexpected, surreal or cringe things that make people say 'wait, what?'",
    "informative": "a crisp, self-contained insight, tip, fact or explanation worth sharing",
    "scary": "jump scares, tense horror, real danger, panic",
    "high_stakes": "clutch plays, close calls, big wins/losses, confrontations, decisive moments",
    "emotional": "genuine emotion: tears, heartfelt words, wholesome moments",
    "hype": "peak excitement, celebrations, huge reactions",
    "controversial": "hot takes, heated arguments, drama, spicy opinions",
}

SYSTEM = """You are a senior video editor who cuts viral highlight reels from long streams, podcasts and videos.
You read a timestamped transcript excerpt (with sound/chat cues) and pick only the moments that would make a viewer stop scrolling.

Rules:
- A moment must be self-contained: a viewer with no context understands it and it has a payoff (punchline, reveal, reaction, conclusion).
- Include the setup. Start where the setup starts; end right after the payoff/reaction finishes.
- Typical length 10-60 s; up to 90 s for a great story or explanation.
- Be strict. Most excerpts contain 0-2 real highlights. Boring filler, ads, intros/outros, "subscribe" talk, and small talk score low.
- score: 1-10 for how good the clip is on its own (9-10 = exceptional, would go viral; 7-8 = clearly worth including; 5-6 = decent filler; below 5 = skip).
- Sound cues like [laughter] [scream] [cheer] and [chat x4] (chat activity multiple) are strong hints, but judge the content.
- Use the line numbers [N] to mark start_line and end_line (inclusive).
- title: a short punchy clip title (max 8 words) in the video's language. reason: one sentence why it's good."""


def _schema(categories: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "moments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                        "category": {"type": "string", "enum": categories},
                        "score": {"type": "integer", "minimum": 1, "maximum": 10},
                        "title": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["start_line", "end_line", "category", "score", "title", "reason"],
                },
            }
        },
        "required": ["moments"],
    }


def _cue(t0: float, t1: float, hop: float, tags: list[list[str]], chat: np.ndarray | None) -> str:
    a, b = int(t0 / hop), int(t1 / hop) + 1
    cues = sorted({t for frame in tags[a:b] for t in frame})
    s = "".join(f" [{c}]" for c in cues)
    if chat is not None and len(chat) and chat[a:b].size:
        m = float(chat[a:b].max())
        if m > 0.25:
            s += f" [chat x{1 + 3 * m:.0f}]"
    return s


def windows(sentences: list[dict], size: float, overlap: float) -> list[tuple[int, int]]:
    out = []
    i = 0
    n = len(sentences)
    while i < n:
        t0 = sentences[i]["start"]
        j = i
        while j + 1 < n and sentences[j + 1]["end"] - t0 <= size:
            j += 1
        out.append((i, j))
        if j >= n - 1:
            break
        # next window starts `overlap` seconds before this one ends
        t_next = sentences[j]["end"] - overlap
        k = j
        while k > i + 1 and sentences[k - 1]["start"] >= t_next:
            k -= 1
        i = max(k, i + 1)
    return out


def find_moments(sentences: list[dict], cfg: LLMConfig, fusion: FusionConfig, title: str,
                 hop: float, tags: list[list[str]], chat: np.ndarray | None,
                 progress: ProgressFn = noop_progress,
                 checkpoint: Path | None = None) -> list[dict[str, Any]]:
    """`checkpoint` stores results per transcript window, so a 10-hour stream that is
    interrupted resumes where it stopped instead of re-asking the LLM everything."""
    if not sentences:
        return []
    done: dict[str, list] = load_json(checkpoint) if checkpoint and checkpoint.exists() else {}
    client = Ollama(cfg.host, cfg.timeout)
    if not client.available():
        raise RuntimeError(f"Ollama is not reachable at {cfg.host}. Start it with `ollama serve`.")
    client.ensure_model(cfg.model)
    cats = fusion.categories
    cat_text = "\n".join(f"- {c}: {CATEGORY_HELP.get(c, c)}" for c in cats)
    schema = _schema(cats)
    wins = windows(sentences, cfg.window_seconds, cfg.overlap_seconds)
    log.info("LLM: %d transcript windows with %s", len(wins), cfg.model)
    moments: list[dict] = []
    t_start = time.time()
    n_new = 0
    for wi, (a, b) in enumerate(wins):
        key = f"{a}-{b}"
        if key in done:
            moments.extend(done[key])
            progress("llm", (wi + 1) / len(wins), f"window {wi + 1}/{len(wins)} (cached)")
            continue
        lines = []
        for s in sentences[a: b + 1]:
            lines.append(f"[{s['i']}] ({fmt_ts(s['start'])}) {s['text']}{_cue(s['start'], s['end'], hop, tags, chat)}")
        user = (f"Video title: {title}\nCategories:\n{cat_text}\n\n"
                f"Transcript excerpt {fmt_ts(sentences[a]['start'])}-{fmt_ts(sentences[b]['end'])}:\n"
                + "\n".join(lines)
                + "\n\nReturn the highlight moments in this excerpt (empty list if none).")
        try:
            res = client.chat_json(cfg.model, SYSTEM, user, schema, temperature=cfg.temperature,
                                   num_ctx=cfg.num_ctx, think=cfg.think)
        except Exception as e:  # keep going; one bad window shouldn't kill a 6h job
            log.warning("Window %d skipped: %s", wi, e)
            continue
        found = []
        for m in res.get("moments", []):
            s0, s1 = int(m["start_line"]), int(m["end_line"])
            s0 = min(max(s0, a), b)
            s1 = min(max(s1, s0), b)
            found.append({
                "start": sentences[s0]["start"], "end": sentences[s1]["end"],
                "s0": s0, "s1": s1,
                "category": m.get("category", "hype"),
                "llm_score": max(1, min(10, int(m.get("score", 5)))),
                "title": (m.get("title") or "").strip()[:80],
                "reason": (m.get("reason") or "").strip()[:300],
                "source": "llm",
            })
        moments.extend(found)
        done[key] = found
        if checkpoint:
            save_json(checkpoint, done)
        n_new += 1
        rate = (time.time() - t_start) / n_new
        eta = rate * (len(wins) - wi - 1)
        progress("llm", (wi + 1) / len(wins), f"window {wi + 1}/{len(wins)}, ~{eta / 60:.0f} min left")
    return dedupe(moments)


def dedupe(moments: list[dict], iou_thr: float = 0.5) -> list[dict]:
    """Overlapping windows report the same moment twice; keep the higher-scored one."""
    moments = sorted(moments, key=lambda m: -m["llm_score"])
    kept: list[dict] = []
    for m in moments:
        dup = False
        for k in kept:
            inter = max(0.0, min(m["end"], k["end"]) - max(m["start"], k["start"]))
            union = max(m["end"], k["end"]) - min(m["start"], k["start"])
            if union > 0 and inter / union >= iou_thr:
                dup = True
                break
        if not dup:
            kept.append(m)
    return sorted(kept, key=lambda m: m["start"])
