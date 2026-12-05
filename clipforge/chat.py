"""Chat replay parsing -> message-rate 'hype' curve.

Supported inputs:
  * yt-dlp YouTube live chat replay  (source.live_chat.json, one JSON object per line)
  * TwitchDownloader chat JSON       (TwitchDownloaderCLI chatdownload --id ... -o chat.json)
  * chat-downloader JSON/JSONL       (items with time_in_seconds)
  * simple CSV/TSV                   (first column = seconds or HH:MM:SS, rest = message)
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from .utils import log

HYPE_RE = re.compile(
    r"(lol|lmao|lmfao|rofl|kek|omegalul|lul|xd|haha|jaja|😂|🤣|💀|w+t+f+|omg|pog|poggers|"
    r"clip (it|that)|no way|holy|wtf|\?\?\?|!!!|monkas|pepega|kekw|ayo|bruh|insane)",
    re.I)


def _hms(s: str) -> float:
    parts = [float(p) for p in s.strip().split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def parse_chat(path: str) -> list[dict]:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    msgs: list[dict] = []
    if p.suffix.lower() in (".csv", ".tsv", ".txt"):
        delim = "\t" if p.suffix.lower() == ".tsv" else ","
        for row in csv.reader(text.splitlines(), delimiter=delim):
            if not row:
                continue
            try:
                t = _hms(row[0])
            except ValueError:
                continue
            msgs.append({"t": t, "text": delim.join(row[1:])})
        return msgs

    try:
        data = json.loads(text)
        lines = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:  # JSON lines
        lines = []
        for l in text.splitlines():
            if l.strip():
                try:
                    lines.append(json.loads(l))
                except json.JSONDecodeError:
                    pass

    for obj in lines:
        # TwitchDownloader
        if isinstance(obj, dict) and "comments" in obj:
            for c in obj["comments"]:
                body = c.get("message", {}).get("body", "")
                msgs.append({"t": float(c.get("content_offset_seconds", 0)), "text": body})
            continue
        # chat-downloader
        if isinstance(obj, dict) and "time_in_seconds" in obj:
            msgs.append({"t": float(obj["time_in_seconds"]), "text": obj.get("message", "")})
            continue
        # yt-dlp youtube live_chat
        if isinstance(obj, dict) and "replayChatItemAction" in obj:
            act = obj["replayChatItemAction"]
            off = float(act.get("videoOffsetTimeMsec", 0)) / 1000.0
            for a in act.get("actions", []):
                item = a.get("addChatItemAction", {}).get("item", {})
                r = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
                if not r:
                    continue
                runs = r.get("message", {}).get("runs", [])
                body = "".join(x.get("text") or x.get("emoji", {}).get("shortcuts", [""])[0] for x in runs)
                msgs.append({"t": off, "text": body, "paid": "liveChatPaidMessageRenderer" in item})
    msgs.sort(key=lambda m: m["t"])
    log.info("Chat: parsed %d messages from %s", len(msgs), p.name)
    return msgs


def chat_curve(msgs: list[dict], duration: float, hop: float = 0.5,
               delay: float = 6.0) -> np.ndarray:
    """Message rate with hype keywords weighted x3, relative to the local baseline.
    Chat reacts *after* the moment, so the curve is shifted back by `delay` seconds."""
    n = int(duration / hop) + 1
    rate = np.zeros(n)
    for m in msgs:
        i = int((m["t"] - delay) / hop)
        if 0 <= i < n:
            w = 1.0 + (2.0 if HYPE_RE.search(m["text"] or "") else 0.0) + (2.0 if m.get("paid") else 0.0)
            rate[i] += w
    if rate.sum() == 0:
        return rate
    # 10 s smoothing window
    k = np.ones(int(10 / hop)) / int(10 / hop)
    sm = np.convolve(rate, k, mode="same")
    # baseline: rolling 5-minute median (coarse grid for speed)
    win = int(300 / hop)
    step = max(1, win // 10)
    centers = np.arange(0, n, step)
    base = np.array([np.median(sm[max(0, c - win // 2): c + win // 2 + 1]) for c in centers])
    base = np.interp(np.arange(n), centers, base) + 1e-3
    ratio = sm / base
    return np.clip((ratio - 1.2) / 3.0, 0, 1)    # 4x baseline -> ~1.0
