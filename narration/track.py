"""Timing for a finished voiceover track: `narration time episodes/ep01 --track narration.wav`.

Use it when you have the joined audio but not the per-beat clips or timing.json. The script is
force-aligned to the audio with PocketSphinx, whose English model ships inside the pip package, so
nothing is downloaded at run time. The audio itself is copied unchanged.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from . import audio as A
from .align import norm
from .script import Script, load_script
from .timing import group_captions

ASR_SR = 16000
# words missing from the CMU dictionary, as ARPAbet phones
EXTRA_WORDS = {"zoomed": "Z UW M D", "morphism": "M AO R F IH Z AH M", "morphisms": "M AO R F IH Z AH M Z"}


def _pieces(word: str) -> list[str]:
    """Dictionary words to listen for: "bird's-eye" -> ["bird's", "eye"]."""
    return [p for p in (norm(x) for x in word.split("-")) if p]


def align_clip(clip: np.ndarray, words: list[str]) -> list[tuple[float, float]]:
    """(start, end) of every script word in a 16 kHz clip that contains exactly those words."""
    from pocketsphinx import Decoder

    dec = Decoder(samprate=ASR_SR, loglevel="FATAL")
    pieces = [_pieces(w) for w in words]
    for p in {p for ps in pieces for p in ps}:
        if dec.lookup_word(p) is None:
            if p not in EXTRA_WORDS:
                raise ValueError(f'no pronunciation for "{p}"; add it to EXTRA_WORDS in {__file__}')
            dec.add_word(p, EXTRA_WORDS[p], True)
    dec.set_align_text(" ".join(p for ps in pieces for p in ps))
    dec.start_utt()
    dec.process_raw((np.clip(clip, -1, 1) * 32767).astype("<i2").tobytes(), full_utt=True)
    dec.end_utt()
    heard = [(s.start_frame / 100, (s.end_frame + 1) / 100) for s in dec.seg() or []
             if not s.word.startswith(("<", "["))]
    if len(heard) != sum(map(len, pieces)):
        raise ValueError(f"could not align: {' '.join(words)}")
    out, i = [], 0
    for ps in pieces:
        out.append((heard[i][0], heard[i + len(ps) - 1][1]))
        i += len(ps)
    return out


def track_timing(script: Script, track: np.ndarray, audio_name: str) -> dict:
    """Same layout as timing.build_timing, measured on a finished 16 kHz track."""
    clips = A.split_on_silence(track, len(script.beats), ASR_SR)
    t, beats = 0.0, []
    for i, (beat, clip) in enumerate(zip(script.beats, clips)):
        words, marks = beat.tokens()
        wl = [{"text": w, "start": round(t + s, 3), "end": round(t + e, 3)}
              for w, (s, e) in zip(words, align_clip(clip, words))]
        end = t + len(clip) / ASR_SR
        beats.append({
            "id": beat.id, "index": i, "start": round(t, 3), "end": round(end, 3),
            "speech_start": wl[0]["start"], "speech_end": wl[-1]["end"],
            "narration": beat.spoken, "on_screen": beat.on_screen, "words": wl,
            "marks": {k: wl[j]["start"] if j < len(wl) else wl[-1]["end"] for k, j in marks.items()},
        })
        t = end
    return {"episode": script.episode, "title": script.title, "fps": script.fps, "duration": round(t, 3),
            "audio": audio_name, "source": "track", "beats": beats, "captions": group_captions(beats)}


def time_track(episode_dir: str | Path, track: str | Path, log=print) -> dict:
    from .pipeline import _write
    ep, track = Path(episode_dir), Path(track)
    out = ep / "build"
    out.mkdir(exist_ok=True)
    timing = track_timing(load_script(ep), A.decode(track, ASR_SR), "narration.wav")
    if track.resolve() != (out / "narration.wav").resolve():
        shutil.copyfile(track, out / "narration.wav")
    _write(out, timing)
    for b in timing["beats"]:
        log(f"  {b['id']}: {b['speech_start']:6.2f} to {b['speech_end']:6.2f} s")
    log(f"done: {timing['duration']:.2f} s -> {out}/timing.json, captions.srt")
    return timing
