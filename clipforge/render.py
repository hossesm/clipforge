"""ffmpeg rendering: individual clips (frame-accurate) and the merged highlight reel."""
from __future__ import annotations

import functools
import shutil
from pathlib import Path

from .config import RenderConfig
from .utils import ProgressFn, log, media_info, noop_progress, run, slugify


@functools.lru_cache(maxsize=None)
def _encoder_works(enc: str) -> bool:
    res = run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.2",
               "-c:v", enc, "-f", "null", "-"], check=False)
    return res.returncode == 0


def pick_encoder(cfg: RenderConfig) -> str:
    if cfg.video_codec != "auto":
        return cfg.video_codec
    for enc in ("h264_nvenc", "h264_videotoolbox", "h264_qsv"):
        if _encoder_works(enc):
            return enc
    return "libx264"


def _venc_args(enc: str, cfg: RenderConfig) -> list[str]:
    if enc == "libx264":
        return ["-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf)]
    if enc == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(cfg.crf), "-b:v", "0"]
    if enc == "h264_videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-q:v", "65"]
    return ["-c:v", enc]


def _srt_time(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)) % 1000:03d}"


def write_clip_srt(words: list[dict], start: float, end: float, path: Path, max_words: int = 7) -> bool:
    """Short, punchy caption groups (social-media style) relative to clip start."""
    ws = [w for w in words if w["start"] >= start - 0.05 and w["end"] <= end + 0.05]
    if not ws:
        return False
    groups, cur = [], []
    for w in ws:
        cur.append(w)
        if len(cur) >= max_words or w["word"].strip().endswith((".", "!", "?", ",")):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    lines = []
    for i, g in enumerate(groups, 1):
        a = g[0]["start"] - start
        b = (groups[i][0]["start"] - start) if i < len(groups) else g[-1]["end"] - start + 0.3
        b = min(b, g[-1]["end"] - start + 0.6)
        text = "".join(w["word"] for w in g).strip()
        lines.append(f"{i}\n{_srt_time(a)} --> {_srt_time(b)}\n{text}\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    return True


def _esc_filter_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return s.replace(":", r"\:").replace("'", r"\'")


def render_clip(src: str, clip: dict, out: Path, cfg: RenderConfig, info: dict, words: list[dict],
                enc: str) -> Path:
    start, end = float(clip["start"]), float(clip["end"])
    dur = end - start
    out.parent.mkdir(parents=True, exist_ok=True)
    W, H = info["width"] or 1280, info["height"] or 720
    fps = round(info["fps"] or 30, 3)
    # build one filter_complex: [0:v] -> geometry -> fps/format -> subs -> title -> [vout]
    if cfg.vertical == "blur":
        geo = ("split[a][b];[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
               "boxblur=20:2[bg];[b]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
    elif cfg.vertical:
        geo = "crop=ih*9/16:ih,scale=1080:1920"
    else:
        geo = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
    vf = [geo, f"fps={fps}", "format=yuv420p"]
    if cfg.burn_subtitles:
        srt = out.with_suffix(".srt")
        if write_clip_srt(words, start, end, srt):
            fs = 13 if cfg.vertical else 20
            vf.append(f"subtitles='{_esc_filter_path(srt)}':force_style='Fontsize={fs},Bold=1,"
                      f"Outline=2,Shadow=0,MarginV={60 if cfg.vertical else 30},Alignment=2'")
    if cfg.title_cards and clip.get("title"):
        t = clip["title"].replace("'", "\u2019").replace(":", r"\:").replace("%", r"\%")
        vf.append(f"drawtext=text='{t}':x=(w-text_w)/2:y=h*0.06:fontsize=h*0.045:fontcolor=white:"
                  f"box=1:boxcolor=black@0.55:boxborderw=18:enable='lt(t,3.5)'")
    graph = "[0:v]" + ",".join(vf) + "[vout]"
    af = ["afade=t=in:d=0.12", f"afade=t=out:st={max(0.0, dur - 0.15):.3f}:d=0.15"]
    if cfg.loudnorm:
        af.insert(0, "loudnorm=I=-16:TP=-1.5:LRA=11")
    af.append("aresample=48000")
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", src, "-t", f"{dur:.3f}",
           "-filter_complex", graph, "-map", "[vout]"]
    cmd += _venc_args(enc, cfg)
    if info.get("has_audio", True):
        cmd += ["-map", "0:a:0", "-af", ",".join(af), "-c:a", "aac", "-b:a", cfg.audio_bitrate, "-ac", "2"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(out)]
    try:
        run(cmd)
    except RuntimeError:
        if enc != "libx264":
            log.warning("Encoder %s failed, retrying with libx264", enc)
            return render_clip(src, clip, out, cfg, info, words, "libx264")
        raise
    return out


def merge(clips: list[Path], out: Path, cfg: RenderConfig, enc: str, has_audio: bool = True) -> Path:
    if not clips:
        raise ValueError("no clips to merge")
    if len(clips) == 1:
        shutil.copy(clips[0], out)
        return out
    if cfg.transition in ("", "none", None):
        lst = out.with_suffix(".txt")
        lst.write_text("".join(f"file '{p.resolve()}'\n" for p in clips))
        run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-c", "copy", "-movflags", "+faststart", str(out)])
        lst.unlink(missing_ok=True)
        return out
    td = cfg.transition_duration
    durs = [media_info(p)["duration"] for p in clips]
    inputs: list[str] = []
    for p in clips:
        inputs += ["-i", str(p)]
    fc, vprev, aprev, off = [], "[0:v]", "[0:a]", 0.0
    for i in range(1, len(clips)):
        off += durs[i - 1] - td
        vo, ao = f"[v{i}]", f"[a{i}]"
        fc.append(f"{vprev}[{i}:v]xfade=transition={cfg.transition}:duration={td}:offset={off:.3f}{vo}")
        if has_audio:
            fc.append(f"{aprev}[{i}:a]acrossfade=d={td}{ao}")
        vprev, aprev = vo, ao
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(fc), "-map", vprev]
    if has_audio:
        cmd += ["-map", aprev, "-c:a", "aac", "-b:a", cfg.audio_bitrate]
    cmd += _venc_args(enc, cfg) + ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    try:
        run(cmd)
    except RuntimeError:
        if enc != "libx264":
            return merge(clips, out, cfg, "libx264", has_audio)
        raise
    return out


def render_all(src: str, plan: list[dict], out_dir: Path, cfg: RenderConfig, words: list[dict],
               progress: ProgressFn = noop_progress) -> dict:
    info = media_info(src)
    enc = pick_encoder(cfg)
    log.info("Rendering %d clips with %s", len(plan), enc)
    clip_dir = out_dir / "clips"
    if clip_dir.exists():
        shutil.rmtree(clip_dir)
    files = []
    active = [c for c in sorted(plan, key=lambda c: c.get("order", 0)) if c.get("enabled", True)]
    for i, c in enumerate(active):
        name = f"{i + 1:02d}-{c.get('category', 'clip')}-{slugify(c.get('title') or c['id'])}.mp4"
        files.append(render_clip(src, c, clip_dir / name, cfg, info, words, enc))
        progress("render", (i + 1) / (len(active) + 1), f"clip {i + 1}/{len(active)}")
    reel = out_dir / ("highlights-vertical.mp4" if cfg.vertical else "highlights.mp4")
    if files:
        merge(files, reel, cfg, enc, info["has_audio"])
    progress("render", 1.0, "done")
    return {"clips": [str(f) for f in files], "reel": str(reel) if files else None, "encoder": enc}
