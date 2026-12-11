import json

import numpy as np

from narration import audio as A
from narration.align import AsrWord, map_words, match_ratio
from narration.lexicon import Lexicon
from narration.script import Beat, load_script
from narration.timing import Timing, group_captions, placeholder_timing

SCRIPT = """
episode: 9
title: Test
padding: {lead_in: 0.5, between_beats: 0.4, tail: 1.0}
beats:
  - id: intro
    narration: "Every arrow has a {f}start. We write: f, from A to B."
  - id: outro
    narration: "Next time: two arrows."
    say: "Next time, two arrows!"
"""


def tone(sec, sr=A.SR, f=220):
    t = np.arange(int(sec * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def silence(sec, sr=A.SR):
    return np.zeros(int(sec * sr), dtype=np.float32)


def test_tokens_and_marks():
    b = Beat("x", 0, "Shrinks to a {dot}single dot. {end}")
    words, marks = b.tokens()
    assert words == ["Shrinks", "to", "a", "single", "dot."]
    assert marks == {"dot": 3, "end": 5}
    assert b.spoken == "Shrinks to a single dot."


def test_lexicon():
    lex = Lexicon({"A": "Ay", "f": "eff"}, {".pdf": "dot P D F"})
    assert lex.apply("We write: f, from A to B.") == "We write: eff, from Ay to B."
    assert lex.apply("A whole space.") == "A whole space."  # sentence-initial article
    assert lex.apply("Save as .pdf.") == "Save as dot P D F."


def test_map_words_handles_respelling_and_missing():
    script = ["Save", "it", "as", ".docx", "now."]
    asr = [AsrWord("Save", 0.0, 0.3), AsrWord("it", 0.3, 0.5), AsrWord("as", 0.5, 0.7),
           AsrWord("dot", 0.8, 1.0), AsrWord("docks", 1.0, 1.4)]
    times, rep = map_words(script, asr, clip_len=2.0)
    assert times[3][0] == 0.8  # ".docx" heard as "dot docks"
    assert times[4][1] <= 2.0
    assert all(b[0] >= a[0] for a, b in zip(times, times[1:]))
    assert rep.matched == 3 / 5


def test_match_ratio_penalizes_skips():
    exp = "one two three four".split()
    assert match_ratio(exp, [AsrWord(w, 0, 0) for w in exp]) == 1.0
    assert match_ratio(exp, [AsrWord(w, 0, 0) for w in ["one", "four"]]) == 0.5


def test_trim_and_split():
    take = np.concatenate([silence(0.6), tone(1.0), silence(0.4), tone(0.5), silence(1.2),
                           tone(0.8), silence(0.9), tone(0.7), silence(0.5)])
    trimmed, cut = A.trim(take)
    assert 0.5 < cut < 0.6
    parts = A.split_on_silence(take, 3)
    lens = [len(p) / A.SR for p in parts]
    # cuts land in the 1.2 s and 0.9 s pauses, not the short 0.4 s one
    assert 2.4 < lens[0] < 3.2 and 1.4 < lens[1] < 2.0


def test_find_beat_files(tmp_path):
    for n in ["b1.wav", "02.wav", "beat3_take2.wav", "beat3.wav"]:
        (tmp_path / n).write_bytes(b"")
    got = A.find_beat_files(tmp_path, ["b1", "b2", "b3"])
    assert got[0].name == "b1.wav" and got[1].name == "02.wav" and got[2].name == "beat3_take2.wav"


def test_placeholder_timing_and_helpers(tmp_path):
    (tmp_path / "script.yaml").write_text(SCRIPT)
    sc = load_script(tmp_path)
    assert sc.beats[1].say == "Next time, two arrows!"
    t = placeholder_timing(sc)
    b0, b1 = t["beats"]
    assert b0["start"] == 0 and b0["speech_start"] == 0.5
    assert b0["end"] == b1["start"] and b1["end"] == t["duration"]
    assert b0["clip_end"] < b1["start"] < b1["clip_start"]
    assert b0["marks"]["f"] == b0["words"][4]["start"]
    tm = Timing(json.loads(json.dumps(t)))
    assert tm.mark("f") == b0["marks"]["f"]
    w = tm.word("intro", "B")
    cap, idx = tm.caption_at(w["start"] + 0.01)
    assert cap["words"][idx]["text"] == "B."
    assert tm.beat_at(b1["start"] + 0.01)["id"] == "outro"


def test_captions_short_and_within_beats():
    beats = [{"id": "a", "words": [{"text": t, "start": i * 0.3, "end": i * 0.3 + 0.25}
                                   for i, t in enumerate("one two three, four five six seven eight".split())]}]
    caps = group_captions(beats)
    assert [" ".join(w["text"] for w in c["words"]) for c in caps] == [
        "one two three,", "four five six", "seven eight"]
    assert all(c["end"] <= n["start"] for c, n in zip(caps, caps[1:]))
