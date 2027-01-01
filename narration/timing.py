"""The timing file (timing.json) that the animation reads, plus estimates from text alone.

All times are seconds on the final narration track. Layout:
{
  "episode", "title", "fps", "duration", "audio" (file name or null), "source" ("audio"|"placeholder"),
  "beats": [{"id", "index", "start", "end", "speech_start", "speech_end", "narration", "on_screen",
             "words": [{"text", "start", "end"}], "marks": {"name": t}, "align": {...}}],
  "captions": [{"start", "end", "beat", "words": [{"text", "start", "end"}]}]
}
A beat runs from `start` to the next beat's `start` (the last one to `duration`), so scenes cut on beats.
"""
from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

from .script import Script

BREAK_AFTER = (".", ",", "?", "!", ":", ";", "—", "–")


def estimate_words(words: list[str]) -> tuple[list[tuple[float, float]], float]:
    """Rough read-aloud timing (~150 wpm with pauses at punctuation). Returns word times and beat length."""
    t, out = 0.0, []
    for w in words:
        d = 0.12 + 0.06 * len(w.strip(".,?!:;\"'“”"))
        out.append((t, t + d))
        t += d
        if w.endswith((".", "?", "!", ".\"", "?\"", "!\"", ".”")):
            t += 0.4
        elif w.endswith((",", ";", ":", "—", ",\"", ",”")):
            t += 0.18
    if out:
        t = out[-1][1]
    return out, t


def group_captions(beats: list[dict], max_chars: int = 16, max_words: int = 4, max_gap: float = 0.45) -> list[dict]:
    """Short caption chunks for a 9:16 frame; never spans beats, breaks after punctuation or pauses."""
    caps: list[dict] = []
    for b in beats:
        cur: list[dict] = []
        for i, w in enumerate(b["words"]):
            cur.append(w)
            text = " ".join(x["text"] for x in cur)
            nxt = b["words"][i + 1] if i + 1 < len(b["words"]) else None
            too_long = nxt is not None and len(text) + 1 + len(nxt["text"]) > max_chars
            pause = nxt is not None and nxt["start"] - w["end"] > max_gap
            if (nxt is None or w["text"].endswith(BREAK_AFTER) or too_long or pause
                    or len(cur) >= max_words):
                caps.append({"start": round(cur[0]["start"], 3), "end": round(cur[-1]["end"], 3), "beat": b["id"], "words": cur})
                cur = []
    caps = _merge_orphans(caps, max_gap)
    # hold each caption until the next one appears, up to 0.6 s of silence
    for c, n in zip(caps, caps[1:] + [None]):
        hold = c["end"] + 0.6
        c["end"] = round(min(hold, n["start"]) if n else hold, 3)
    return caps


def _merge_orphans(caps: list[dict], max_gap: float, max_chars: int = 21) -> list[dict]:
    """Join a lone last word ("time.") to the chunk before it when the line still fits the frame."""
    out: list[dict] = []
    for c in caps:
        p = out[-1] if out else None
        if (p and len(c["words"]) == 1 and p["beat"] == c["beat"]
                and not p["words"][-1]["text"].endswith((".", "?", "!"))
                and c["start"] - p["end"] <= max_gap
                and len(" ".join(w["text"] for w in p["words"] + c["words"])) <= max_chars):
            p["words"] = p["words"] + c["words"]
            p["end"] = c["end"]
        else:
            out.append(c)
    return out


def build_timing(script: Script, beat_words: list[list[tuple[float, float]]], beat_lens: list[float],
                 audio_name: str | None, source: str, reports: list[dict] | None = None) -> dict:
    """Lay beats end to end with the script's padding and produce the timing dict.
    `beat_words[i]` are word times local to beat i's clip, `beat_lens[i]` the clip length."""
    pad = script.padding
    t = pad.lead_in
    beats = []
    for i, beat in enumerate(script.beats):
        words, marks = beat.tokens()
        local = beat_words[i]
        assert len(local) == len(words), (beat.id, len(local), len(words))
        wl = [{"text": w, "start": round(t + s, 3), "end": round(t + e, 3)} for w, (s, e) in zip(words, local)]
        mk = {}
        for name, idx in marks.items():
            mk[name] = wl[idx]["start"] if idx < len(wl) else round(t + beat_lens[i], 3)
        beats.append({
            "id": beat.id, "index": i, "start": None, "end": None,
            "speech_start": wl[0]["start"] if wl else round(t, 3),
            "speech_end": wl[-1]["end"] if wl else round(t, 3),
            "clip_start": round(t, 3), "clip_end": round(t + beat_lens[i], 3),
            "narration": beat.spoken, "on_screen": beat.on_screen, "words": wl, "marks": mk,
        })
        if reports:
            beats[-1]["align"] = reports[i]
        t += beat_lens[i] + (pad.between_beats if i < len(script.beats) - 1 else 0)
    duration = round(t + pad.tail, 3)
    # scene boundaries: beat 0 starts at 0; later beats start halfway through the preceding gap
    for i, b in enumerate(beats):
        b["start"] = 0.0 if i == 0 else round((beats[i - 1]["clip_end"] + b["clip_start"]) / 2, 3)
    for i, b in enumerate(beats):
        b["end"] = beats[i + 1]["start"] if i + 1 < len(beats) else duration
    return {
        "episode": script.episode, "title": script.title, "fps": script.fps, "duration": duration,
        "audio": audio_name, "source": source, "beats": beats, "captions": group_captions(beats),
    }


def placeholder_timing(script: Script) -> dict:
    words, lens = [], []
    for beat in script.beats:
        w, _ = beat.tokens()
        times, length = estimate_words(w)
        words.append(times)
        lens.append(length)
    return build_timing(script, words, lens, audio_name=None, source="placeholder")


def write_srt(timing: dict, path: Path) -> None:
    def ts(x: float) -> str:
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
    lines = []
    for n, c in enumerate(timing["captions"], 1):
        lines += [str(n), f"{ts(c['start'])} --> {ts(c['end'])}", " ".join(w["text"] for w in c["words"]), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


@dataclass
class Timing:
    """Read-side helper for the animation code."""
    data: dict

    @property
    def fps(self) -> int:
        return self.data["fps"]

    @property
    def duration(self) -> float:
        return self.data["duration"]

    @property
    def n_frames(self) -> int:
        return int(round(self.duration * self.fps))

    def beat(self, key: str | int) -> dict:
        if isinstance(key, int):
            return self.data["beats"][key]
        return next(b for b in self.data["beats"] if b["id"] == key)

    def beat_at(self, t: float) -> dict:
        starts = [b["start"] for b in self.data["beats"]]
        return self.data["beats"][max(0, bisect_right(starts, t) - 1)]

    def mark(self, name: str) -> float:
        for b in self.data["beats"]:
            if name in b["marks"]:
                return b["marks"][name]
        raise KeyError(name)

    def word(self, beat: str | int, text: str, nth: int = 0) -> dict:
        """The nth word in a beat whose text (ignoring punctuation/case) matches."""
        from .align import norm
        hits = [w for w in self.beat(beat)["words"] if norm(w["text"]) == norm(text)]
        return hits[nth]

    def caption_at(self, t: float) -> tuple[dict | None, int | None]:
        """(caption showing at t, index of the word being spoken or last spoken in it)."""
        for c in self.data["captions"]:
            if c["start"] <= t < c["end"]:
                idx = None
                for i, w in enumerate(c["words"]):
                    if w["start"] <= t:
                        idx = i
                return c, idx
        return None, None

    def frame(self, t: float) -> int:
        return int(round(t * self.fps))

    def progress(self, t: float, start: float, end: float) -> float:
        """0..1 progress of t through [start, end], clamped (handy for easing)."""
        if end <= start:
            return 1.0 if t >= end else 0.0
        return min(1.0, max(0.0, (t - start) / (end - start)))


def load_timing(path: str | Path) -> Timing:
    path = Path(path)
    if path.is_dir():
        path = path / "build" / "timing.json"
    return Timing(json.loads(path.read_text(encoding="utf-8")))
