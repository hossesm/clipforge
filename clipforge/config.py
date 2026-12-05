"""Configuration: one dataclass tree, loadable from YAML, with hardware profiles."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

PROFILE_DIR = Path(__file__).parent / "profiles"


@dataclass
class ASRConfig:
    backend: str = "auto"            # auto | faster-whisper | mlx-whisper
    model: str = "large-v3-turbo"    # any faster-whisper model name or HF path
    device: str = "auto"             # auto | cuda | cpu
    compute_type: str = "auto"       # auto | float16 | int8_float16 | int8
    language: str | None = None      # None = auto-detect
    beam_size: int = 5
    vad_filter: bool = True


@dataclass
class LLMConfig:
    enabled: bool = True
    host: str = "http://localhost:11434"
    model: str = "qwen3.5:9b"
    temperature: float = 0.2
    num_ctx: int = 16384
    window_seconds: float = 240.0     # transcript window sent per request
    overlap_seconds: float = 45.0
    timeout: float = 600.0
    think: bool = False               # disable "thinking" for speed on reasoning models
    window_fraction: float = 1.0      # <1: cheap pre-scan picks the most promising windows (CPU speed-up)


@dataclass
class VisionConfig:
    enabled: bool = True
    model: str = ""                  # "" = reuse llm.model (Qwen3.5 is natively multimodal)
    frames_per_clip: int = 4
    frame_width: int = 640
    max_candidates: int = 40          # only the top-N candidates are re-checked visually


@dataclass
class AudioConfig:
    loudness: bool = True
    events: bool = True               # needs `pip install clipforge[audio]`
    events_model: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    events_hop_seconds: float = 2.0
    events_window_seconds: float = 4.0
    device: str = "auto"


@dataclass
class IngestConfig:
    max_height: int = 1080            # download resolution cap for URLs (720 saves a lot of disk on 10 h VODs)


@dataclass
class ChatConfig:
    enabled: bool = True              # download/parse live chat replay when available


@dataclass
class ScenesConfig:
    enabled: bool = True
    threshold: float = 27.0
    downscale: int = 0                # 0 = auto


@dataclass
class FusionConfig:
    # weights of each signal in the final score (normalised 0..1 each)
    w_llm: float = 0.50
    w_vision: float = 0.15
    w_audio_events: float = 0.12
    w_loudness: float = 0.08
    w_chat: float = 0.15
    # categories hsn cares about; LLM is told to look for these
    categories: list[str] = field(default_factory=lambda: [
        "funny", "bizarre", "informative", "scary", "high_stakes",
        "emotional", "hype", "controversial",
    ])
    category_boost: dict[str, float] = field(default_factory=dict)  # e.g. {"funny": 1.2}


@dataclass
class SelectConfig:
    target_duration: float = -1.0     # seconds of final reel; -1 = auto (~1.5 % of video, 3-20 min); 0 = no limit
    max_clips: int = 0                # 0 = auto (target / 20 s)
    min_clip: float = 8.0
    max_clip: float = 90.0
    min_score: float = 0.35
    pad_before: float = 1.0           # context added before the moment
    pad_after: float = 1.2
    min_gap: float = 5.0              # merge clips closer than this
    chronological: bool = True        # reel order: chronological or by score


@dataclass
class RenderConfig:
    video_codec: str = "auto"         # auto | libx264 | h264_nvenc | h264_videotoolbox
    crf: int = 20
    preset: str = "medium"
    audio_bitrate: str = "192k"
    transition: str = "fade"          # none | fade | dissolve | wipeleft | slideleft ...
    transition_duration: float = 0.4
    vertical: bool = False            # 9:16 centre crop for Shorts/TikTok
    burn_subtitles: bool = False
    title_cards: bool = False         # small caption with the clip title at clip start
    loudnorm: bool = True


@dataclass
class Config:
    work_dir: str = "runs"
    ingest: IngestConfig = field(default_factory=IngestConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    chat: ChatConfig = field(default_factory=ChatConfig)
    scenes: ScenesConfig = field(default_factory=ScenesConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    select: SelectConfig = field(default_factory=SelectConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(obj: Any, data: dict[str, Any]) -> Any:
    for f in fields(obj):
        if f.name not in data:
            continue
        cur = getattr(obj, f.name)
        val = data[f.name]
        if is_dataclass(cur) and isinstance(val, dict):
            _merge(cur, val)
        else:
            setattr(obj, f.name, val)
    return obj


def list_profiles() -> list[str]:
    return sorted(p.stem for p in PROFILE_DIR.glob("*.yaml"))


def detect_profile() -> str:
    """Pick a hardware profile automatically: NVIDIA VRAM tier, Apple Silicon, or CPU."""
    import platform
    import shutil
    import subprocess

    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mac"
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            mb = max(int(x) for x in out.split() if x.strip().isdigit())
            return "gpu-24gb" if mb >= 22000 else "gpu-12gb" if mb >= 11000 else "gpu-8gb"
        except Exception:
            pass
    return "cpu"


def load_config(profile: str | None = None, path: str | None = None,
                overrides: dict[str, Any] | None = None) -> Config:
    cfg = Config()
    if profile in (None, "", "auto"):
        profile = detect_profile()
    if profile:
        p = PROFILE_DIR / f"{profile}.yaml"
        if not p.exists():
            raise SystemExit(f"Unknown profile '{profile}'. Available: {', '.join(list_profiles())}")
        _merge(cfg, yaml.safe_load(p.read_text()) or {})
    if path:
        _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    if overrides:
        _merge(cfg, overrides)
    return cfg


def config_from_dict(d: dict[str, Any]) -> Config:
    return _merge(Config(), copy.deepcopy(d))


def set_dotted(d: dict[str, Any], key: str, value: str) -> None:
    """Apply `section.key=value` CLI overrides, parsing value as YAML scalar."""
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = yaml.safe_load(value)
