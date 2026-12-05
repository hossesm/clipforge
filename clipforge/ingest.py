"""Get the source video onto disk (local file or URL via yt-dlp) plus chat replay if any."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from .utils import log, media_info, run

URL_RE = re.compile(r"^https?://", re.I)


def is_url(s: str) -> bool:
    return bool(URL_RE.match(s))


def download(url: str, out_dir: Path, max_height: int = 1080, want_chat: bool = True,
             cookies_from_browser: str | None = None) -> dict:
    """Download with yt-dlp. Returns {"video": path, "chat": path|None, "title": str}."""
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("source.*"))
    existing = [p for p in existing if p.suffix in (".mp4", ".mkv", ".webm")]
    opts = {
        "outtmpl": str(out_dir / "source.%(ext)s"),
        "format": (f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/"
                   f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "concurrent_fragment_downloads": 8,
        "writesubtitles": want_chat,
        "subtitleslangs": ["live_chat", "rechat"] if want_chat else [],
        "skip_download": bool(existing),
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    log.info("Downloading %s", url)
    with yt_dlp.YoutubeDL(opts) as ydl:
        try:
            info = ydl.extract_info(url, download=True)
        except yt_dlp.utils.DownloadError as e:
            if want_chat and "subtitle" in str(e).lower():
                log.warning("Chat download failed (%s); retrying without chat", e)
                opts["writesubtitles"] = False
                with yt_dlp.YoutubeDL(opts) as ydl2:
                    info = ydl2.extract_info(url, download=True)
            else:
                raise
    videos = [p for p in out_dir.glob("source.*") if p.suffix in (".mp4", ".mkv", ".webm")]
    if not videos:
        raise RuntimeError("yt-dlp finished but no video file was found")
    chat = next((p for p in out_dir.glob("source.*") if "live_chat" in p.name or "rechat" in p.name), None)
    return {"video": str(videos[0]), "chat": str(chat) if chat else None,
            "title": info.get("title") or "video", "url": url}


def prepare_source(src: str, run_dir: Path, chat_file: str | None = None,
                   max_height: int = 1080, want_chat: bool = True,
                   cookies_from_browser: str | None = None) -> dict:
    if is_url(src):
        meta = download(src, run_dir / "source", max_height, want_chat, cookies_from_browser)
    else:
        p = Path(src).expanduser().resolve()
        if not p.exists():
            raise SystemExit(f"File not found: {p}")
        meta = {"video": str(p), "chat": None, "title": p.stem, "url": None}
    if chat_file:
        dst = run_dir / "source" / ("chat" + Path(chat_file).suffix)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(chat_file, dst)
        meta["chat"] = str(dst)
    meta.update(media_info(meta["video"]))
    if not meta["has_audio"]:
        log.warning("Source has no audio track; only visual analysis will work.")
    return meta


def extract_audio(video: str, out: Path, rate: int = 16000) -> Path:
    """Mono 16 kHz wav used by ASR, loudness and audio-event models."""
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", str(rate),
         "-c:a", "pcm_s16le", str(out)])
    return out
