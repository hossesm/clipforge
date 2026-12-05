"""Audio signals: loudness/excitement curve and AudioSet sound events (laughter, screams...)."""
from __future__ import annotations

import wave

import numpy as np

from .config import AudioConfig
from .utils import ProgressFn, log, noop_progress, torch_device

HOP = 0.5  # seconds per loudness frame

# AudioSet labels -> our categories
EVENT_GROUPS: dict[str, list[str]] = {
    "laughter": ["Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle", "Baby laughter"],
    "scream": ["Screaming", "Yell", "Shout", "Children shouting", "Battle cry", "Wail, moan"],
    "cheer": ["Cheering", "Applause", "Crowd", "Whoop", "Clapping"],
    "crying": ["Crying, sobbing", "Whimper", "Baby cry, infant cry"],
    "impact": ["Explosion", "Gunshot, gunfire", "Machine gun", "Glass", "Shatter", "Smash, crash",
               "Boom", "Burst, pop", "Thump, thud"],
    "alarm": ["Siren", "Alarm", "Smoke detector, smoke alarm", "Buzzer"],
    "music": ["Music"],
}
EVENT_WEIGHT = {"laughter": 1.0, "scream": 1.0, "cheer": 0.9, "crying": 0.8,
                "impact": 0.8, "alarm": 0.6, "music": 0.0}


def wav_info(path: str) -> tuple[int, int]:
    with wave.open(path, "rb") as w:
        return w.getframerate(), w.getnframes()


def read_wav(path: str, start: float = 0.0, dur: float | None = None) -> tuple[np.ndarray, int]:
    """Read [start, start+dur) seconds of a 16-bit mono wav as float32 (no full load)."""
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        a = min(int(start * sr), w.getnframes())
        n = w.getnframes() - a if dur is None else min(int(dur * sr), w.getnframes() - a)
        w.setpos(a)
        data = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    return data, sr


def iter_wav(path: str, chunk_s: float = 600.0, overlap_s: float = 0.0):
    """Yield (t0, samples, sr) chunks; memory stays ~chunk size even for 20 h files."""
    sr, total = wav_info(path)
    dur = total / sr
    t = 0.0
    while t < dur:
        x, _ = read_wav(path, t, chunk_s + overlap_s)
        yield t, x, sr
        t += chunk_s


def loudness_curve(wav: str) -> dict:
    """RMS dB per 0.5s frame plus an 'excitement' score: how far above the local
    (≈2 min) median the loudness is. Captures yelling, sudden noise, hype."""
    parts = []
    for _, x, sr in iter_wav(wav, 600.0):     # 10-minute chunks (exact multiple of HOP)
        n = int(sr * HOP)
        f = len(x) // n
        if f:
            parts.append(np.sqrt(np.mean(x[: f * n].reshape(f, n) ** 2, axis=1) + 1e-10))
    if not parts:
        return {"hop": HOP, "db": [], "excite": []}
    rms = np.concatenate(parts)
    frames = len(rms)
    db = 20 * np.log10(rms + 1e-10)
    win = int(120 / HOP)
    # rolling median via strided percentile on a downsampled grid (fast enough for 10h)
    step = max(1, win // 8)
    centers = np.arange(0, frames, step)
    med = np.array([np.median(db[max(0, c - win // 2): c + win // 2 + 1]) for c in centers])
    med_full = np.interp(np.arange(frames), centers, med)
    excite = np.clip((db - med_full) / 12.0, 0, 1)   # +12 dB over local median -> 1.0
    # short smoothing so single clicks don't count
    k = np.ones(3) / 3
    excite = np.convolve(excite, k, mode="same")
    return {"hop": HOP, "db": np.round(db, 2).tolist(), "excite": np.round(excite, 3).tolist()}


def audio_events(wav: str, cfg: AudioConfig, progress: ProgressFn = noop_progress) -> dict | None:
    """Run an AudioSet classifier over sliding windows. Returns per-hop group probabilities."""
    try:
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
    except ImportError:
        log.warning("Audio events disabled: install extras with `pip install -e .[audio]`")
        return None
    device = torch_device(cfg.device)
    log.info("Audio events: %s on %s", cfg.events_model, device)
    fe = ASTFeatureExtractor.from_pretrained(cfg.events_model)
    model = ASTForAudioClassification.from_pretrained(cfg.events_model).to(device).eval()
    if device == "cuda":
        model = model.half()
    labels = model.config.id2label
    name_to_idx = {v: int(k) for k, v in labels.items()}
    group_idx = {g: [name_to_idx[n] for n in names if n in name_to_idx] for g, names in EVENT_GROUPS.items()}

    hop = cfg.events_hop_seconds
    win = cfg.events_window_seconds
    sr, total = wav_info(wav)
    duration = total / sr
    starts_all = np.arange(0, max(duration - win, 0) + 1e-6, hop)
    out = {g: [] for g in EVENT_GROUPS}
    bs = 32 if device != "cpu" else 8
    chunk = 600.0                              # read 10 min at a time
    done = 0
    for c0 in np.arange(0, duration, chunk):
        x, _ = read_wav(wav, c0, chunk + win)
        starts = starts_all[(starts_all >= c0) & (starts_all < c0 + chunk)]
        for b in range(0, len(starts), bs):
            batch = [x[int((s - c0) * sr): int((s - c0 + win) * sr)] for s in starts[b: b + bs]]
            feats = fe(batch, sampling_rate=sr, return_tensors="pt")["input_values"].to(device)
            if device == "cuda":
                feats = feats.half()
            with torch.no_grad():
                probs = torch.sigmoid(model(feats).logits).float().cpu().numpy()
            for g, idx in group_idx.items():
                out[g].extend(np.round(probs[:, idx].max(axis=1) if idx else np.zeros(len(batch)), 3).tolist())
            done += len(batch)
            progress("audio_events", min(1.0, done / max(1, len(starts_all))), f"{starts[b] / 3600:.1f} h")
    return {"hop": hop, "window": win, "groups": out}


def events_to_curve(ev: dict | None, duration: float, hop: float = HOP) -> tuple[np.ndarray, list[list[str]]]:
    """Resample event probs to the common timeline; also returns dominant tags per frame."""
    n = int(duration / hop) + 1
    curve = np.zeros(n)
    tags: list[list[str]] = [[] for _ in range(n)]
    if not ev:
        return curve, tags
    t_ev = np.arange(len(next(iter(ev["groups"].values())))) * ev["hop"] + ev["window"] / 2
    t = np.arange(n) * hop
    for g, vals in ev["groups"].items():
        w = EVENT_WEIGHT.get(g, 0)
        if not vals:
            continue
        v = np.interp(t, t_ev, np.array(vals), left=0, right=0)
        # probabilities from AudioSet models are low-ish; 0.3 is already confident
        v = np.clip(v / 0.3, 0, 1)
        if w:
            curve = np.maximum(curve, v * w)
        for i in np.nonzero(v > 0.6)[0]:
            tags[i].append(g)
    return curve, tags
