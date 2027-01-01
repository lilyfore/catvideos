"""Route geometry, caption grouping, the track aligner's text handling, and episode 1 drawing from placeholder timing."""
import math
from pathlib import Path

import pytest

from animate.draw import Canvas, length, point_at, route, section
from animate.render import load_scenes
from animate.style import H, SS, W
from narration.script import load_script
from narration.timing import Timing, placeholder_timing
from narration.track import _pieces, track_timing

EP = Path(__file__).resolve().parents[1] / "episodes" / "ep01"


def test_route_ends_and_sections():
    p = route((0, 0), (300, 200), "h")
    assert p[0] == (0, 0) and p[-1] == (300, 200)
    assert p[1][1] == 0  # leaves horizontally
    half = section(p, 0, length(p) / 2)
    assert math.isclose(length(half), length(p) / 2, rel_tol=1e-6)
    assert point_at(p, 1e9)[0] == (300, 200)


def test_captions_have_no_lone_last_words():
    caps = [" ".join(w["text"] for w in c["words"]) for c in placeholder_timing(load_script(EP))["captions"]]
    assert "One vector at a time." in caps and "a start and an end." in caps
    assert max(map(len, caps)) <= 21


def test_pieces():
    assert _pieces("bird's-eye") == ["bird's", "eye"]
    assert _pieces("time.") == ["time"]


def test_track_timing_finds_beats(monkeypatch):
    import numpy as np
    import narration.track as tr
    script = load_script(EP)
    tone = 0.3 * np.sin(np.arange(16000) * 0.2).astype("float32")
    gap = np.zeros(8000, "float32")
    track = np.concatenate([x for _ in script.beats for x in (gap, tone)] + [gap])
    monkeypatch.setattr(tr, "align_clip", lambda clip, words: [(i * 0.01, i * 0.01 + 0.01) for i in range(len(words))])
    d = track_timing(script, track, "narration.wav")
    assert d["duration"] == pytest.approx(len(track) / 16000, abs=0.01)
    assert [b["start"] for b in d["beats"]][1:] == pytest.approx([1.75 + 1.5 * i for i in range(7)], abs=0.05)
    assert all(a["end"] == b["start"] for a, b in zip(d["beats"], d["beats"][1:]))


def test_ep01_draws_every_beat():
    T = Timing(placeholder_timing(load_script(EP)))
    scenes = load_scenes(EP)
    for b in T.data["beats"]:
        for k in (0.0, 0.5, 0.95):
            c = Canvas()
            scenes.draw(c, b["start"] + k * (b["end"] - b["start"]), T)
            assert c.img.size == (W * SS, H * SS)
            assert len(c.img.reduce(8).getcolors(1 << 20)) > 3
