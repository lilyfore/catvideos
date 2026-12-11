"""Audio helpers: decode with ffmpeg, trim and split on silence with numpy, write and loudness-normalize."""
from __future__ import annotations

import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 48000
FRAME = 0.01  # analysis frame, seconds
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".webm"}


def decode(path: str | Path, sr: int = SR) -> np.ndarray:
    """Any audio file -> mono float32 in [-1, 1] at `sr`."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def write_wav(path: str | Path, audio: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def frame_db(audio: np.ndarray, sr: int = SR) -> np.ndarray:
    """RMS level per 10 ms frame, in dBFS."""
    n = int(sr * FRAME)
    k = len(audio) // n
    if k == 0:
        return np.full(1, -120.0)
    frames = audio[: k * n].reshape(k, n)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6))


def voiced_mask(audio: np.ndarray, sr: int = SR, rel_db: float = -35.0, floor_db: float = -55.0) -> np.ndarray:
    """Frames louder than `rel_db` below the clip's loud level (95th pct), and above an absolute floor."""
    db = frame_db(audio, sr)
    ref = np.percentile(db, 95)
    return db > max(ref + rel_db, floor_db)


def trim(audio: np.ndarray, sr: int = SR, pre: float = 0.05, post: float = 0.12) -> tuple[np.ndarray, float]:
    """Cut leading/trailing silence, keeping a little air. Returns (audio, seconds cut from the start)."""
    mask = voiced_mask(audio, sr)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return audio, 0.0
    start = max(0, int((idx[0] * FRAME - pre) * sr))
    end = min(len(audio), int(((idx[-1] + 1) * FRAME + post) * sr))
    return audio[start:end], start / sr


def silences(audio: np.ndarray, sr: int = SR, min_len: float = 0.3) -> list[tuple[float, float]]:
    """(start, end) seconds of silent runs of at least `min_len`, excluding the edges of the clip."""
    mask = voiced_mask(audio, sr)
    runs, start = [], None
    for i, v in enumerate(mask):
        if not v and start is None:
            start = i
        elif v and start is not None:
            runs.append((start, i))
            start = None
    voiced = np.flatnonzero(mask)
    if voiced.size == 0:
        return []
    first, last = voiced[0], voiced[-1]
    return [(a * FRAME, b * FRAME) for a, b in runs
            if (b - a) * FRAME >= min_len and a > first and b <= last]


def split_on_silence(audio: np.ndarray, n_parts: int, sr: int = SR) -> list[np.ndarray]:
    """Split one long take into `n_parts` beats at the n_parts-1 longest pauses."""
    if n_parts <= 1:
        return [audio]
    gaps = silences(audio, sr, min_len=0.25)
    if len(gaps) < n_parts - 1:
        raise ValueError(f"found only {len(gaps)} pauses but the script has {n_parts} beats; "
                         "leave a clear pause (about 1 s) between beats, or record one clip per beat")
    longest = sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)[: n_parts - 1]
    cuts = sorted(int((a + b) / 2 * sr) for a, b in longest)
    bounds = [0, *cuts, len(audio)]
    return [audio[bounds[i]:bounds[i + 1]] for i in range(n_parts)]


def find_beat_files(audio_dir: Path, beat_ids: list[str]) -> dict[int, Path] | Path:
    """Map beat index -> clip, matching file stems to beat ids or beat numbers (b3, beat03, 03, 3_take2).
    If the folder holds exactly one audio file and there are several beats, return that path (one long take)."""
    files = sorted(p for p in audio_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise FileNotFoundError(f"no audio files in {audio_dir}")
    if len(files) == 1 and len(beat_ids) > 1:
        return files[0]
    found: dict[int, Path] = {}
    for p in files:
        stem = p.stem.lower()
        idx = next((i for i, b in enumerate(beat_ids) if stem == b.lower()), None)
        if idx is None:
            m = re.search(r"(\d+)", stem)
            if m:
                idx = int(m.group(1)) - 1
        if idx is None or not 0 <= idx < len(beat_ids):
            continue
        # later files (e.g. "_take2") sort after and win, so re-records replace earlier takes
        found[idx] = p
    missing = [beat_ids[i] for i in range(len(beat_ids)) if i not in found]
    if missing:
        raise FileNotFoundError(f"no clip for beats: {', '.join(missing)} in {audio_dir}")
    return found


def loudnorm(src: Path, dst: Path, target_lufs: float = -14.0, true_peak: float = -1.0) -> dict:
    """Two-pass EBU R128 loudness normalization (linear, so timing is untouched)."""
    flt = f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11"
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(src), "-af", flt + ":print_format=json",
                        "-f", "null", "-"], check=True, capture_output=True, text=True)
    stats = json.loads(r.stderr[r.stderr.rindex("{"):r.stderr.rindex("}") + 1])
    flt2 = (f"{flt}:measured_I={stats['input_i']}:measured_TP={stats['input_tp']}"
            f":measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}"
            f":offset={stats['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", flt2, "-ar", str(SR),
                    "-ac", "1", "-c:a", "pcm_s16le", str(dst)], check=True)
    return stats
