"""Build an episode's narration: episodes/<ep>/audio/* -> episodes/<ep>/build/{narration.wav, timing.json, captions.srt}."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import audio as A
from .script import load_script
from .timing import build_timing, estimate_words, placeholder_timing, write_srt

WARN_MATCH = 0.85


def _scaled_estimate(words: list[str], clip_len: float) -> list[tuple[float, float]]:
    """Text-based word times stretched to fit a real clip (used with --no-align)."""
    times, est = estimate_words(words)
    lead, tail = 0.05, 0.12
    k = max(clip_len - lead - tail, 0.01) / max(est, 0.01)
    return [(lead + s * k, lead + e * k) for s, e in times]


def build(episode_dir: str | Path, *, placeholder: bool = False, align: bool = True,
          model: str | None = None, target_lufs: float = -14.0, log=print) -> dict:
    ep = Path(episode_dir)
    script = load_script(ep)
    out = ep / "build"
    out.mkdir(exist_ok=True)
    audio_dir = ep / "audio"
    has_audio = audio_dir.is_dir() and any(p.suffix.lower() in A.AUDIO_EXTS for p in audio_dir.iterdir())

    if placeholder or not has_audio:
        if not placeholder:
            log(f"no audio in {audio_dir}; writing placeholder timing from the script text")
        timing = placeholder_timing(script)
        _write(out, timing)
        log(f"placeholder: {len(script.beats)} beats, {timing['duration']:.1f} s")
        return timing

    ids = [b.id for b in script.beats]
    tts_manifest = audio_dir / "tts.json"
    tts_texts = ({k: v["text"] for k, v in json.loads(tts_manifest.read_text()).items()}
                 if tts_manifest.exists() else {})
    found = A.find_beat_files(audio_dir, ids)
    if isinstance(found, Path):
        log(f"one take ({found.name}); splitting into {len(ids)} beats at the longest pauses")
        clips = A.split_on_silence(A.decode(found), len(ids))
    else:
        clips = [A.decode(found[i]) for i in range(len(ids))]
        log("clips: " + ", ".join(f"{ids[i]}={found[i].name}" for i in range(len(ids))))

    clip_dir = out / "clips"
    shutil.rmtree(clip_dir, ignore_errors=True)
    clip_dir.mkdir()
    trimmed, words_local, lens, reports = [], [], [], []
    for beat, raw in zip(script.beats, clips):
        clip, _ = A.trim(raw)
        path = clip_dir / f"{beat.id}.wav"
        A.write_wav(path, clip)
        length = len(clip) / A.SR
        words, _ = beat.tokens()
        if align:
            from .align import DEFAULT_MODEL, map_words, match_ratio, transcribe
            asr = transcribe(path, prompt=beat.spoken, model=model or DEFAULT_MODEL)
            times, rep = map_words(words, asr, length)
            if beat.id in tts_texts:  # TTS read a respelled line ("eff, from Ay to Bee"): score against that too
                rep.matched = max(rep.matched, match_ratio(tts_texts[beat.id].split(), asr))
            rep_d = {"matched": round(rep.matched, 3), "missing": rep.missing, "extra": rep.extra,
                     "heard": rep.transcript}
            flag = "" if rep.matched >= WARN_MATCH else "  <-- check this take"
            log(f"  {beat.id}: {length:5.2f} s, {rep.matched:.0%} of words matched{flag}")
            if rep.matched < WARN_MATCH:
                log(f"      script: {beat.spoken}\n      heard:  {rep.transcript}")
        else:
            times, rep_d = _scaled_estimate(words, length), None
            log(f"  {beat.id}: {length:5.2f} s (word times estimated, not aligned)")
        trimmed.append(clip)
        words_local.append(times)
        lens.append(length)
        reports.append(rep_d)

    pad = script.padding
    sil = lambda s: np.zeros(int(round(s * A.SR)), dtype=np.float32)  # noqa: E731
    parts = [sil(pad.lead_in)]
    for i, c in enumerate(trimmed):
        parts.append(c)
        parts.append(sil(pad.between_beats if i < len(trimmed) - 1 else pad.tail))
    with tempfile.TemporaryDirectory() as td:
        raw_path = Path(td) / "raw.wav"
        A.write_wav(raw_path, np.concatenate(parts))
        A.loudnorm(raw_path, out / "narration.wav", target_lufs=target_lufs)

    timing = build_timing(script, words_local, lens, audio_name="narration.wav", source="audio",
                          reports=reports if align else None)
    _write(out, timing)
    log(f"done: {timing['duration']:.2f} s -> {out}/narration.wav, timing.json, captions.srt")
    return timing


def _write(out: Path, timing: dict) -> None:
    (out / "timing.json").write_text(json.dumps(timing, indent=1, ensure_ascii=False), encoding="utf-8")
    write_srt(timing, out / "captions.srt")
