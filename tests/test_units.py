import json

import numpy as np

from clipforge import analyze, chat, fusion, transcribe
from clipforge.config import SelectConfig, load_config, set_dotted


def words_from(text, t0, step=0.3):
    out = []
    for k, w in enumerate(text.split()):
        out.append({"start": t0 + k * step, "end": t0 + k * step + 0.25, "word": " " + w, "p": 1.0})
    return out


def test_sentences_split_on_punct_and_pause():
    tr = {"segments": [{"start": 0, "end": 10, "text": "", "words":
                        words_from("Hello there. How are you?", 0) + words_from("Long pause after", 5)}]}
    s = transcribe.to_sentences(tr)
    assert [x["text"] for x in s] == ["Hello there.", "How are you?", "Long pause after"]


def test_windows_cover_everything_with_overlap():
    sents = [{"i": i, "start": i * 5.0, "end": i * 5.0 + 4} for i in range(200)]
    w = analyze.windows(sents, 240, 45)
    assert w[0][0] == 0 and w[-1][1] == 199
    for (a0, b0), (a1, b1) in zip(w, w[1:]):
        assert a1 <= b0 and a1 > a0


def test_snap_never_cuts_mid_sentence():
    sents = [{"i": 0, "start": 10.0, "end": 14.0, "text": "a"}, {"i": 1, "start": 15.0, "end": 22.0, "text": "b"}]
    sel = SelectConfig(min_clip=3, pad_before=0, pad_after=0)
    s, e = fusion.snap(12.0, 18.0, sents, [], 100, sel)
    assert s == 10.0 and e == 22.0


def test_select_respects_target_and_merges():
    cands = [{"id": f"c{i}", "start": i * 40.0, "end": i * 40.0 + 20, "score": 1 - i * 0.05, "category": "funny"}
             for i in range(10)]
    cands.append({"id": "dup", "start": 21.0, "end": 26.0, "score": 0.97, "category": "funny"})
    out = fusion.select(cands, SelectConfig(target_duration=65, min_score=0.1))
    assert sum(c["end"] - c["start"] for c in out) <= 65 * 1.05 + 1
    assert out == sorted(out, key=lambda c: c["start"])
    assert out[0]["end"] == 26.0  # dup merged into first clip


def test_chat_parsers(tmp_path):
    p = tmp_path / "chat.json"
    p.write_text(json.dumps({"comments": [{"content_offset_seconds": 10 + i * 0.1, "message": {"body": "LUL"}}
                                          for i in range(50)]}))
    msgs = chat.parse_chat(str(p))
    assert len(msgs) == 50
    c = chat.chat_curve(msgs + [{"t": t, "text": "hi"} for t in range(0, 600, 20)], 600)
    assert np.argmax(c) * 0.5 < 15
    yt = tmp_path / "x.live_chat.json"
    yt.write_text("\n".join(json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": "5000", "actions": [
        {"addChatItemAction": {"item": {"liveChatTextMessageRenderer": {"message": {"runs": [{"text": "lol"}]}}}}}]}})
        for _ in range(3)))
    assert len(chat.parse_chat(str(yt))) == 3


def test_config_profiles_and_overrides():
    d = {}
    set_dotted(d, "llm.model", "qwen3.5:27b")
    set_dotted(d, "select.target_duration", "120")
    cfg = load_config("gpu-24gb", None, d)
    assert cfg.llm.model == "qwen3.5:27b" and cfg.select.target_duration == 120


def test_chunked_transcription_resumes(tmp_path, monkeypatch):
    import subprocess
    import wave as wv

    wav = tmp_path / "a.wav"
    # 250 s: speech-like tone with a silent gap around 95 s (the boundary should land there)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "sine=f=200:d=250:sample_rate=16000", "-af",
                    "volume='if(between(t,94,96),0,1)':eval=frame", "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
                   check=True)
    monkeypatch.setattr(transcribe, "CHUNK_S", 100.0)
    b = transcribe.chunk_bounds(str(wav), chunk_s=100.0, search_s=30.0)
    assert len(b) == 2 and 94 <= b[0][1] <= 96   # no tiny tail chunk
    calls = []

    def fake_load(backend, cfg):
        def eng(x, language):
            calls.append(len(x))
            return {"language": "en", "segments": [{"start": 1.0, "end": 2.0, "text": "hi.",
                                                    "words": [{"start": 1.0, "end": 2.0, "word": " hi.", "p": 1}]}]}
        return eng

    monkeypatch.setattr(transcribe, "_load", fake_load)
    from clipforge.config import ASRConfig
    out = transcribe.transcribe(str(wav), ASRConfig(), 250, cache_dir=tmp_path / "ck")
    assert len(calls) == 2
    assert [round(s["start"]) for s in out["segments"]] == [1, round(b[1][0] + 1)]
    # second run: everything comes from checkpoints
    transcribe.transcribe(str(wav), ASRConfig(), 250, cache_dir=tmp_path / "ck")
    assert len(calls) == 2


def test_auto_target():
    s = fusion.resolve_auto(SelectConfig(), 10 * 3600)
    assert s.target_duration == 540 and s.max_clips == 27
    assert fusion.resolve_auto(SelectConfig(), 600).target_duration == 180


def test_prescan_keeps_cued_windows_and_coverage():
    sents = []
    for i in range(2400):  # 4 h of 6 s sentences
        text = "plain filler words here"
        if i % 300 == 150:
            text = "haha no way, that is insane!"
        sents.append({"i": i, "start": i * 6.0, "end": i * 6.0 + 4, "text": text})
    wins = analyze.windows(sents, 300, 40)
    keep = analyze.rank_windows(wins, sents, 0.5, None, 0.2)
    assert len(keep) <= round(len(wins) * 0.2) + 1
    cued = {wi for wi, (a, b) in enumerate(wins) if any(i % 300 == 150 for i in range(a, b + 1))}
    assert cued <= set(keep)
    # at least one window from every 30-minute bucket
    buckets = {int(sents[wins[k][0]]["start"] // 1800) for k in keep}
    assert buckets == set(range(8))
