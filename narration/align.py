"""Word-level alignment: transcribe a clip with faster-whisper, then map the timestamps
onto the script's own words (so captions use the script's spelling, e.g. ".docx")."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

DEFAULT_MODEL = "small.en"


@dataclass
class AsrWord:
    text: str
    start: float
    end: float


@dataclass
class AlignReport:
    matched: float  # share of script words matched exactly
    missing: list[str] = field(default_factory=list)  # script words not heard
    extra: list[str] = field(default_factory=list)  # heard but not in the script
    transcript: str = ""


def norm(word: str) -> str:
    w = word.lower().replace("’", "'")
    return re.sub(r"[^a-z0-9']", "", w).strip("'")


@lru_cache(maxsize=2)
def _model(name: str, device: str = "auto"):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device=device, compute_type="int8")


_device = "auto"  # becomes "cpu" once the GPU libraries turn out to be unusable


def transcribe(path: str | Path, prompt: str = "", model: str = DEFAULT_MODEL) -> list[AsrWord]:
    global _device
    try:
        return _transcribe(path, prompt, model, _device)
    except RuntimeError as e:
        # CTranslate2 needs the CUDA 12 cuBLAS, which a newer PyTorch doesn't ship; it only notices
        # on the first encode ("Library cublas64_12.dll is not found or cannot be loaded").
        if _device == "cpu" or "cannot be loaded" not in str(e):
            raise
        print(f"  speech recognition: {e}; using the CPU instead")
        _device = "cpu"
        return _transcribe(path, prompt, model, _device)


def _transcribe(path: str | Path, prompt: str, model: str, device: str) -> list[AsrWord]:
    segments, _ = _model(model, device).transcribe(str(path), language="en", word_timestamps=True,
                                                   initial_prompt=prompt or None, beam_size=5,
                                                   condition_on_previous_text=False)
    return [AsrWord(w.word.strip(), float(w.start), float(w.end))
            for seg in segments for w in (seg.words or []) if w.word.strip()]


def _spread(words: list[str], t0: float, t1: float) -> list[tuple[float, float]]:
    """Share [t0, t1] among words in proportion to their length."""
    weights = [max(len(norm(w)), 1) for w in words]
    total = sum(weights)
    out, t = [], t0
    for wt in weights:
        d = (t1 - t0) * wt / total
        out.append((t, t + d))
        t += d
    return out


def map_words(script_words: list[str], asr: list[AsrWord], clip_len: float) -> tuple[list[tuple[float, float]], AlignReport]:
    """Give every script word a (start, end) within the clip."""
    s = [norm(w) for w in script_words]
    a = [norm(w.text) for w in asr]
    times: list[tuple[float, float] | None] = [None] * len(s)
    report = AlignReport(matched=0.0, transcript=" ".join(w.text for w in asr))
    matched = 0
    for op, i1, i2, j1, j2 in SequenceMatcher(None, s, a, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                times[i1 + k] = (asr[j1 + k].start, asr[j1 + k].end)
            matched += i2 - i1
        elif op == "replace":
            # e.g. script ".docx" vs heard "dot docx": spread the heard span over the script words
            times[i1:i2] = _spread(script_words[i1:i2], asr[j1].start, asr[j2 - 1].end)
            report.missing += script_words[i1:i2]
            report.extra += [w.text for w in asr[j1:j2]]
        elif op == "delete":
            report.missing += script_words[i1:i2]
        elif op == "insert":
            report.extra += [w.text for w in asr[j1:j2]]
    # fill words nobody heard into the gap between their neighbours
    i = 0
    while i < len(times):
        if times[i] is None:
            j = i
            while j < len(times) and times[j] is None:
                j += 1
            t0 = times[i - 1][1] if i > 0 else 0.0
            t1 = times[j][0] if j < len(times) else clip_len
            times[i:j] = _spread(script_words[i:j], t0, max(t1, t0))
            i = j
        else:
            i += 1
    # keep words monotonic and inside the clip
    fixed, last = [], 0.0
    for st, en in times:  # type: ignore[misc]
        st = min(max(st, last), clip_len)
        en = min(max(en, st), clip_len)
        fixed.append((st, en))
        last = st
    report.matched = matched / len(s) if s else 1.0
    return fixed, report


def match_ratio(expected: list[str], asr: list[AsrWord]) -> float:
    """Share of expected words heard in order (1.0 = every word, no skips)."""
    e = [norm(w) for w in expected if norm(w)]
    a = [norm(w.text) for w in asr if norm(w.text)]
    if not e:
        return 1.0
    hit = sum(b.size for b in SequenceMatcher(None, e, a, autojunk=False).get_matching_blocks())
    return hit / max(len(e), len(a))
