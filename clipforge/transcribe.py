"""Speech-to-text with word timestamps (faster-whisper on CUDA/CPU, mlx-whisper on Apple)."""
from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any

from .config import ASRConfig
from .utils import ProgressFn, has_cuda, log, noop_progress, slugify

SENT_END = (".", "!", "?", "…", "。", "！", "？", "؟")


def _pick_backend(cfg: ASRConfig) -> str:
    if cfg.backend != "auto":
        return cfg.backend
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx_whisper  # noqa: F401
            return "mlx-whisper"
        except ImportError:
            pass
    return "faster-whisper"


CHUNK_S = 1800.0  # 30-minute chunks: each one is checkpointed to disk


def chunk_bounds(wav: str, chunk_s: float | None = None, search_s: float = 30.0) -> list[tuple[float, float]]:
    """Split the audio into ~chunk_s pieces, moving each boundary to the quietest
    0.25 s inside the last `search_s` seconds so we don't cut through a word."""
    import numpy as np

    from .audio import read_wav, wav_info

    chunk_s = chunk_s or CHUNK_S
    sr, total = wav_info(wav)
    dur = total / sr
    cuts = [0.0]
    t = chunk_s
    while t < dur - 60:
        x, _ = read_wav(wav, t - search_s, search_s)
        n = int(0.25 * sr)
        f = len(x) // n
        if f:
            e = (x[: f * n].reshape(f, n) ** 2).mean(axis=1)
            t = t - search_s + float(np.argmin(e)) * 0.25 + 0.125
        cuts.append(t)
        t += chunk_s
    cuts.append(dur)
    return list(zip(cuts[:-1], cuts[1:]))


def transcribe(wav: str, cfg: ASRConfig, duration: float,
               progress: ProgressFn = noop_progress, cache_dir: Path | None = None) -> dict[str, Any]:
    """Transcribe in checkpointed chunks. If the process dies at hour 7 of a 10 h
    stream, the next run resumes from the last finished chunk."""
    from .audio import read_wav
    from .utils import load_json, save_json

    backend = _pick_backend(cfg)
    bounds = chunk_bounds(wav)
    log.info("ASR: %d chunk(s) of up to %.0f min (%s)", len(bounds), CHUNK_S / 60, backend)
    engine = None
    segs: list[dict] = []
    language = cfg.language
    for k, (t0, t1) in enumerate(bounds):
        ck = cache_dir / f"{slugify(cfg.model)}_{k:03d}_{int(t0)}.json" if cache_dir else None
        if ck and ck.exists():
            part = load_json(ck)
        else:
            if engine is None:
                engine = _load(backend, cfg)
            x, _ = read_wav(wav, t0, t1 - t0)
            part = engine(x, language)
            # shift to absolute time
            for sg in part["segments"]:
                sg["start"] += t0
                sg["end"] += t0
                for w in sg["words"]:
                    w["start"] += t0
                    w["end"] += t0
            if ck:
                save_json(ck, part)
        language = language or part.get("language")   # lock language after the first chunk
        segs.extend(part["segments"])
        progress("transcribe", (k + 1) / len(bounds), f"{t1 / 3600:.1f} h of {duration / 3600:.1f} h")
    return {"language": language, "segments": segs}


def _load(backend: str, cfg: ASRConfig):
    if backend == "mlx-whisper":
        import mlx_whisper

        log.info("ASR: mlx-whisper %s", cfg.model)

        def run_mlx(x, language):
            res = mlx_whisper.transcribe(x, path_or_hf_repo=cfg.model, word_timestamps=True,
                                         language=language, condition_on_previous_text=False)
            segs = []
            for s in res["segments"]:
                words = [{"start": w["start"], "end": w["end"], "word": w["word"],
                          "p": round(w.get("probability", 1.0), 3)} for w in s.get("words", [])]
                segs.append({"start": s["start"], "end": s["end"], "text": s["text"].strip(), "words": words})
            return {"language": res.get("language"), "segments": segs}
        return run_mlx

    from faster_whisper import BatchedInferencePipeline, WhisperModel

    device = cfg.device
    if device == "auto":
        device = "cuda" if has_cuda() else "cpu"
    compute = cfg.compute_type
    if compute == "auto":
        compute = "float16" if device == "cuda" else "int8"
    log.info("ASR: faster-whisper %s on %s (%s)", cfg.model, device, compute)
    model = WhisperModel(cfg.model, device=device, compute_type=compute,
                         cpu_threads=(os.cpu_count() or 4) if device == "cpu" else 0)
    batched = BatchedInferencePipeline(model=model) if device == "cuda" else None

    def run_fw(x, language):
        kw = dict(language=language, beam_size=cfg.beam_size, word_timestamps=True, vad_filter=cfg.vad_filter)
        if batched:  # batched inference is several times faster on GPU
            segments, info = batched.transcribe(x, batch_size=16, **kw)
        else:
            segments, info = model.transcribe(x, condition_on_previous_text=False, **kw)
        out = []
        for seg in segments:
            words = [{"start": w.start, "end": w.end, "word": w.word, "p": round(w.probability, 3)}
                     for w in (seg.words or [])]
            out.append({"start": seg.start, "end": seg.end, "text": seg.text.strip(), "words": words})
        return {"language": info.language, "segments": out}
    return run_fw


def to_sentences(transcript: dict, max_len: float = 20.0, pause: float = 1.2) -> list[dict]:
    """Regroup words into sentence-like units: split at end punctuation, long pauses
    or when a unit exceeds max_len seconds. These are the cut boundaries we snap to."""
    words = [w for s in transcript["segments"] for w in s["words"]]
    if not words:  # fall back to raw segments
        return [{"i": i, "start": s["start"], "end": s["end"], "text": s["text"]}
                for i, s in enumerate(transcript["segments"])]
    sents: list[dict] = []
    cur: list[dict] = []

    def flush():
        if cur:
            text = "".join(w["word"] for w in cur).strip()
            sents.append({"i": len(sents), "start": cur[0]["start"], "end": cur[-1]["end"], "text": text})
            cur.clear()

    for i, w in enumerate(words):
        if cur and (w["start"] - cur[-1]["end"] > pause or w["end"] - cur[0]["start"] > max_len):
            flush()
        cur.append(w)
        if w["word"].strip().endswith(SENT_END):
            flush()
    flush()
    return sents
