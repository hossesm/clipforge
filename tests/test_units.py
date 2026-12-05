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
