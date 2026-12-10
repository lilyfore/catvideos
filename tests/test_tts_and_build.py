"""TTS control flow and the full build, with the models replaced by fakes (no downloads)."""
import json
import subprocess

import numpy as np
import pytest

from narration import audio as A
from narration import pipeline, tts
from narration.align import AsrWord

SCRIPT = """
episode: 1
title: T
tts: {voice: v, seed: 100}
padding: {lead_in: 0.3, between_beats: 0.4, tail: 0.5}
beats:
  - id: b1
    narration: "We write {f}f, from A to B."
  - id: b2
    narration: "Two arrows."
"""


def tone(sec, f=220, sr=A.SR):
    t = np.arange(int(sec * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


@pytest.fixture
def project(tmp_path):
    (tmp_path / "lexicon.yaml").write_text("exact: {A: Ay, B: Bee, f: eff}\n")
    v = tmp_path / "voices" / "v"
    v.mkdir(parents=True)
    A.write_wav(v / "ref.wav", tone(1.0))
    (v / "ref.txt").write_text("hello")
    ep = tmp_path / "episodes" / "ep01"
    ep.mkdir(parents=True)
    (ep / "script.yaml").write_text(SCRIPT)
    return ep


class FakeEngine:
    DEFAULT_MODEL = "fake"
    calls = []

    def __init__(self, *a):
        pass

    def say(self, ref, ref_text, text, seed, s):
        FakeEngine.calls.append((text, seed))
        return np.concatenate([np.zeros(2400), tone(0.2 * len(text.split()), sr=24000), np.zeros(2400)]), 24000


def test_tts_retries_bad_takes_and_caches(project, monkeypatch):
    FakeEngine.calls = []
    monkeypatch.setitem(tts.ENGINES, "qwen3", FakeEngine)
    scores = iter([0.5, 0.95, 1.0])  # b1: bad take, then good; b2: good
    monkeypatch.setattr(tts, "_score", lambda *a: next(scores))
    m = tts.generate(project, log=lambda *a: None)
    assert FakeEngine.calls[0] == ("We write eff, from Ay to Bee.", 100)
    assert [c[1] for c in FakeEngine.calls] == [100, 101, 100]
    assert m["b1"]["seed"] == 101 and m["b1"]["score"] == 0.95
    assert (project / "audio" / "b1.wav").exists() and len(list((project / "audio" / "takes").iterdir())) == 3
    # second run: nothing changed, nothing generated
    FakeEngine.calls = []
    tts.generate(project, log=lambda *a: None)
    assert FakeEngine.calls == []
    # editing one line regenerates only that beat
    (project / "script.yaml").write_text(SCRIPT.replace("Two arrows.", "Three arrows."))
    monkeypatch.setattr(tts, "_score", lambda *a: 1.0)
    tts.generate(project, log=lambda *a: None)
    assert [c[0] for c in FakeEngine.calls] == ["Three arrows."]


def test_build_from_one_take_with_fake_alignment(project, monkeypatch):
    audio = project / "audio"
    audio.mkdir()
    take = np.concatenate([np.zeros(A.SR // 2, np.float32), tone(1.5), np.zeros(A.SR, np.float32),
                           tone(0.8), np.zeros(A.SR // 2, np.float32)])
    A.write_wav(audio / "whole_take.wav", take)

    import narration.align as al

    def fake_transcribe(path, prompt="", model=None):
        words = prompt.split()
        n = len(A.decode(path)) / A.SR
        return [AsrWord(w, n * i / len(words), n * (i + 1) / len(words)) for i, w in enumerate(words)]
    monkeypatch.setattr(al, "transcribe", fake_transcribe)

    t = pipeline.build(project, log=lambda *a: None)
    out = project / "build"
    b1, b2 = t["beats"]
    assert t["source"] == "audio" and b1["align"]["matched"] == 1.0
    assert abs((b1["clip_end"] - b1["clip_start"]) - 1.5) < 0.25
    assert b1["words"][2]["start"] == b1["marks"]["f"]
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(out / "narration.wav")], capture_output=True, text=True).stdout)
    assert abs(dur - t["duration"]) < 0.02
    assert json.loads((out / "timing.json").read_text())["beats"][1]["id"] == "b2"
    assert "We write f," in (out / "captions.srt").read_text()


def test_qwen3_engine_wiring(tmp_path, monkeypatch):
    """The Qwen3 adapter builds the voice prompt once and passes language/temperature through."""
    import sys
    import types

    calls = {"prompt": 0, "gen": []}

    class FakeQwen:
        @classmethod
        def from_pretrained(cls, name, **kw):
            calls["load"] = (name, kw)
            return cls()

        def create_voice_clone_prompt(self, ref_audio, ref_text):
            calls["prompt"] += 1
            return ["prompt"]

        def generate_voice_clone(self, text, language, voice_clone_prompt, **kw):
            calls["gen"].append((text, language, voice_clone_prompt, kw))
            return [np.zeros(100)], 24000

    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False),
                                       bfloat16="bf16", float32="f32")
    monkeypatch.setitem(sys.modules, "qwen_tts", types.SimpleNamespace(Qwen3TTSModel=FakeQwen))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(tts, "_seed_all", lambda seed: None)
    from narration.script import TtsSettings
    eng = tts._Qwen3(None, None)
    assert calls["load"][0] == "Qwen/Qwen3-TTS-12Hz-1.7B-Base" and calls["load"][1]["device_map"] == "cpu"
    s = TtsSettings(temperature=0.7)
    ref = tmp_path / "ref.wav"
    wav, sr = eng.say(ref, "hello there", "Line one.", 1, s)
    eng.say(ref, "hello there", "Line two.", 2, s)
    assert sr == 24000 and wav.dtype == np.float32
    assert calls["prompt"] == 1
    assert calls["gen"][1] == ("Line two.", "English", ["prompt"], {"temperature": 0.7})
    with pytest.raises(ValueError):
        eng.say(ref, "", "x", 1, s)
