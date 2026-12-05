"""Speech-to-text with word timestamps (faster-whisper on CUDA/CPU, mlx-whisper on Apple)."""
from __future__ import annotations

import platform
from typing import Any

from .config import ASRConfig
from .utils import ProgressFn, has_cuda, log, noop_progress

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


def transcribe(wav: str, cfg: ASRConfig, duration: float,
               progress: ProgressFn = noop_progress) -> dict[str, Any]:
    backend = _pick_backend(cfg)
    if backend == "mlx-whisper":
        return _mlx(wav, cfg)
    return _faster_whisper(wav, cfg, duration, progress)


def _faster_whisper(wav: str, cfg: ASRConfig, duration: float, progress: ProgressFn) -> dict:
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    device = cfg.device
    if device == "auto":
        device = "cuda" if has_cuda() else "cpu"
    compute = cfg.compute_type
    if compute == "auto":
        compute = "float16" if device == "cuda" else "int8"
    log.info("ASR: faster-whisper %s on %s (%s)", cfg.model, device, compute)
    model = WhisperModel(cfg.model, device=device, compute_type=compute)
    kwargs = dict(language=cfg.language, beam_size=cfg.beam_size, word_timestamps=True,
                  vad_filter=cfg.vad_filter)
    if device == "cuda":
        # batched inference is several times faster on GPU
        segments, info = BatchedInferencePipeline(model=model).transcribe(wav, batch_size=16, **kwargs)
    else:
        segments, info = model.transcribe(wav, condition_on_previous_text=False, **kwargs)
    out = []
    for seg in segments:
        words = [{"start": w.start, "end": w.end, "word": w.word, "p": round(w.probability, 3)}
                 for w in (seg.words or [])]
        out.append({"start": seg.start, "end": seg.end, "text": seg.text.strip(), "words": words})
        if duration:
            progress("transcribe", min(1.0, seg.end / duration), f"{seg.end/60:.1f} min")
    return {"language": info.language, "segments": out}


def _mlx(wav: str, cfg: ASRConfig) -> dict:
    import mlx_whisper

    log.info("ASR: mlx-whisper %s", cfg.model)
    res = mlx_whisper.transcribe(wav, path_or_hf_repo=cfg.model, word_timestamps=True,
                                 language=cfg.language, condition_on_previous_text=False)
    segs = []
    for s in res["segments"]:
        words = [{"start": w["start"], "end": w["end"], "word": w["word"],
                  "p": round(w.get("probability", 1.0), 3)} for w in s.get("words", [])]
        segs.append({"start": s["start"], "end": s["end"], "text": s["text"].strip(), "words": words})
    return {"language": res.get("language"), "segments": segs}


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
