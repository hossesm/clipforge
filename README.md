# ClipForge

**Fully offline AI highlight extractor for long videos, streams and VODs.**
Give it a 3-hour stream, a podcast, or a YouTube/Twitch URL. It finds the funny, bizarre, informative,
scary and high-stakes moments, cuts them on clean sentence/scene boundaries, and merges them into a
highlight reel. A local web UI lets you review, reorder and trim clips before exporting.
Nothing is uploaded anywhere: every model runs on your machine.

## How it works

```
video / URL ──► yt-dlp download (+ live-chat replay when available)
             └► 16 kHz audio ─► Whisper large-v3-turbo (word timestamps) ─► sentences
                              ├► loudness "excitement" curve (yelling, sudden noise)
                              └► AudioSet sound events (laughter, screams, cheering, explosions…)
             └► chat message-rate + hype keywords (LUL, KEKW, 😂, "clip it"…)

transcript windows (+ sound/chat cues) ─► local LLM (Qwen 3.5 via Ollama) ─► candidate moments
signal peaks with no speech (gameplay, pure reactions)                    ─► extra candidates
top candidates ─► frames ─► vision model (Qwen 3.5 is natively multimodal) ─► visual score

fused score = weighted LLM + vision + audio events + loudness + chat
            ─► snap cuts to sentence starts/ends and nearby shot cuts (never mid-word)
            ─► pick the best set for your target length (diversity across categories)
            ─► ffmpeg: frame-accurate clips, loudness-normalised, optional captions,
               title cards, 9:16 vertical, xfade transitions ─► highlights.mp4 + clips/
```

### Built for very long streams (10+ hours)

- **Bounded memory:** audio is processed in 10-minute pieces, so a 10-hour VOD peaks at ~200 MB of RAM
  for the analysis itself (plus whatever the models need).
- **Resumable:** transcription is checkpointed every 30 minutes of audio and the LLM pass after every
  transcript window. If your PC crashes or you stop it at hour 7, run the same command again and it
  continues where it stopped.
- **No full-video decode:** shot cuts are only searched in short regions around candidate clip edges,
  so the video itself is barely decoded (only audio is read end to end).
- **Scales with length:** reel length defaults to ~1.5 % of the video (3–20 min; a 10-hour stream gives
  ~9 min), and the number of signal candidates and visually checked clips grows with duration.
- Tested with a synthetic 10-hour video: every planted moment was found, analysis overhead outside the
  models took ~1.5 min and rendering ~1 min.

### No GPU?

It works on CPU alone; it's just slower, so treat a 10-hour stream as an overnight job.
The `cpu` profile does a cheap **pre-scan** first: every transcript window is ranked by loudness spikes,
laughter/screams, chat bursts and text cues ("haha", "no way", "!", "important", Persian reactions …),
and the LLM only reads the best 35 % plus at least one window per 30 minutes. In testing this kept every
planted highlight while cutting LLM work by ~65 %.

Rough estimates for a 10-hour stream on a modern 8-core CPU with 16 GB RAM (not measured on real models yet):

| Stage | `cpu` | `cpu-fast` |
|---|---|---|
| Transcription | 3–5 h | 1–1.5 h |
| Sound events | ~30 min | ~20 min |
| LLM | ~45 min | ~20 min |
| Render | ~5 min | ~5 min |

Close other heavy apps; Ollama and Whisper share the CPU. Runs are resumable, so you can stop and continue.

### With a GPU

Estimated time for a 10-hour stream on an RTX 4090 (mostly model time): transcription 5–10 min,
sound events 3–5 min, LLM pass ~30 min with `qwen3.5:9b` or ~60 min with `qwen3.5:27b`,
visual check 5–10 min, rendering 1–3 min. You can start it and let it run.
For URLs, `--max-height 720` cuts the download of a 10-hour VOD roughly in half.

Every stage is cached in `runs/<video>/`, so changing the reel length, re-trimming clips or switching
the LLM doesn't redo transcription.

### Models used (December 2026)

| Job | Default | Why |
|---|---|---|
| Speech-to-text | `faster-whisper large-v3-turbo` (CUDA/CPU), `mlx-whisper` on Apple Silicon | Best accuracy/speed balance with reliable word timestamps in ~100 languages (incl. Persian) |
| Moment finding | `qwen3.5:9b` via Ollama (`qwen3.5:27b` on 24 GB GPUs) | Strong multilingual reasoning, 256K context, structured JSON output |
| Visual check | same Qwen 3.5 model (it accepts images); `qwen3-vl:8b` optional | One model in VRAM instead of two |
| Sound events | `MIT/ast-finetuned-audioset` (Audio Spectrogram Transformer) | Detects laughter, screams, cheering, crying, gunshots, explosions… |
| Shot cuts | ffmpeg scene score, only near clip edges | Clean visual cut points without decoding hours of video |

All are swappable in config (see *Configuration*).

## Install

Requirements: Python 3.10+, [ffmpeg](https://ffmpeg.org/download.html) on PATH, and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/hossesm/clipforge && cd clipforge
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -e ".[audio]"          # [audio] adds the sound-event model (torch); optional but recommended
# Apple Silicon: pip install -e ".[audio,mac]"
ollama serve                       # in another terminal (the desktop app does this for you)
clipforge doctor -p gpu-12gb       # checks ffmpeg, GPU, Ollama and models
```

**NVIDIA GPU:** install a CUDA build of PyTorch first (see pytorch.org) so the audio-event model uses the GPU.
faster-whisper needs cuBLAS + cuDNN 9 for CUDA 12 (`pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` works on Linux/Windows).

Models download automatically on first use (Whisper and AST from Hugging Face, the LLM through Ollama).
After that everything runs offline.

## Use

```bash
# web UI (recommended): paste a path or URL, review clips, render
clipforge ui

# command line, straight to a reel
clipforge run "https://www.youtube.com/watch?v=..." -p gpu-12gb -t 8
clipforge run D:\streams\vod.mp4 -p gpu-24gb -t 10 --subs
clipforge run vod.mp4 --chat chat.json --vertical blur -t 1   # 60 s Shorts/TikTok cut
clipforge run "https://www.twitch.tv/videos/..." --max-height 720  # 10 h VOD, smaller download
clipforge run vod.mp4 --review                                # analyse, then open the UI to edit
clipforge render runs/vod-1a2b3c4d --set render.transition=none
```

Output lands in `runs/<video>/out/`: `highlights.mp4`, `clips/01-funny-….mp4`, and `highlights.md`
(why each clip was picked, with source timestamps).

### Profiles

If you don't pass `-p`, the profile is picked automatically (NVIDIA VRAM tier, Apple Silicon, or CPU).

| Profile | Hardware | ASR | LLM / vision |
|---|---|---|---|
| `cpu` | no GPU (default when none found) | large-v3-turbo int8, greedy | qwen3.5:4b on the top 35 % of windows, vision off |
| `cpu-fast` | no GPU, speed first | whisper small int8 | qwen3.5:2b on the top 25 %, vision off |
| `gpu-8gb` | RTX 3060 Ti / 4060 | large-v3-turbo int8 | qwen3.5:9b |
| `gpu-12gb` | RTX 3060 12GB / 4070 / 4080 | large-v3-turbo fp16 | qwen3.5:9b |
| `gpu-24gb` | RTX 3090 / 4090 / 5090 | large-v3 fp16 | qwen3.5:27b, 6 frames, 60 candidates |
| `mac` | Apple Silicon 16 GB+ | mlx whisper-large-v3-turbo | qwen3.5:9b-mlx |


### Chat (big signal for streams)

- **YouTube live replays:** chat is downloaded automatically by yt-dlp.
- **Twitch VODs:** download chat with [TwitchDownloader](https://github.com/lay295/TwitchDownloader)
  (`TwitchDownloaderCLI chatdownload --id <vod id> -o chat.json`) and pass `--chat chat.json`.
- Also accepts chat-downloader JSON and a simple CSV (`seconds,message`).

### Configuration

Any setting can be changed with a YAML file (`-c my.yaml`) or `--set key=value`:

```yaml
llm:   {model: "qwen3.5:27b", window_seconds: 300}
asr:   {language: fa}              # force Persian instead of auto-detect
fusion:
  categories: [funny, bizarre, informative, scary, high_stakes, emotional, hype, controversial]
  category_boost: {funny: 1.2, informative: 0.9}
  w_chat: 0.25                     # trust chat more
select: {target_duration: 600, max_clip: 60, chronological: false}
render: {transition: dissolve, burn_subtitles: true, vertical: blur}
```

See `clipforge/config.py` for every option.

## Development

```bash
pip install -e ".[dev]" httpx
pytest -q          # unit tests + end-to-end run with a fake ASR/LLM on a synthetic video
```
