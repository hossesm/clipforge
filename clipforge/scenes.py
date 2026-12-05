"""Shot boundary detection with PySceneDetect (used to snap cuts onto scene edges)."""
from __future__ import annotations

from .config import ScenesConfig
from .utils import log


def detect_scenes(video: str, cfg: ScenesConfig) -> list[float]:
    try:
        from scenedetect import ContentDetector, FrameTimecode, SceneManager, open_video
    except ImportError:
        log.warning("PySceneDetect missing; scene snapping disabled")
        return []
    v = open_video(video)
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=cfg.threshold, min_scene_len=15))
    if cfg.downscale:
        sm.downscale = cfg.downscale
    else:
        sm.auto_downscale = True
    # frame_skip keeps long streams tractable (~3x faster, cuts still within ~0.1 s)
    sm.detect_scenes(v, frame_skip=2, show_progress=False)
    sec = (lambda tc: tc.seconds) if hasattr(FrameTimecode, "seconds") else (lambda tc: tc.get_seconds())
    cuts = [sec(s[0]) for s in sm.get_scene_list()][1:]
    log.info("Scenes: %d cuts", len(cuts))
    return cuts
