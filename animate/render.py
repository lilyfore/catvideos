"""Render an episode: one video file per beat, joined, with the voiceover added.

episodes/<ep>/scenes.py provides `draw(canvas, t, timing)`, which paints the frame at time t.
Beat files are reused when neither the code nor the timing changed, and `beats` limits a render to
the beats you edited.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from narration.timing import Timing, load_timing

from .draw import Canvas
from .style import H, W


def load_scenes(ep: Path):
    spec = importlib.util.spec_from_file_location(f"scenes_{ep.name}", ep / "scenes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frame_image(scenes, timing: Timing, t: float):
    c = Canvas()
    scenes.draw(c, t, timing)
    return c.finish()


def stills(episode: str | Path, times: list[float], out: Path | None = None) -> list[Path]:
    ep = Path(episode)
    timing, scenes = load_timing(ep), load_scenes(ep)
    out = out or ep / "build" / "stills"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for t in times:
        paths.append(out / f"{t:06.2f}.png")
        frame_image(scenes, timing, t).save(paths[-1])
    return paths


def _render_range(ep: str, f0: int, f1: int, dst: str) -> str:
    timing, scenes = load_timing(ep), load_scenes(Path(ep))
    tmp = dst + ".part.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(timing.fps),
           "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium",
           "-crf", "16", "-pix_fmt", "yuv420p", "-threads", "1", "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-color_range", "tv", tmp]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for f in range(f0, f1):
            p.stdin.write(frame_image(scenes, timing, f / timing.fps).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {dst}")
    os.replace(tmp, dst)
    return dst


def _fingerprint(ep: Path) -> str:
    h = hashlib.sha256()
    for p in [*sorted(Path(__file__).parent.glob("*.py")), ep / "scenes.py", ep / "build" / "timing.json"]:
        h.update(p.read_bytes())
    return h.hexdigest()


def render(episode: str | Path, beats: list[str] | None = None, workers: int | None = None, log=print) -> Path:
    """Write build/<ep>.mp4. With `beats`, re-render only those and keep the other beat files as they are."""
    ep = Path(episode)
    timing = load_timing(ep)
    seg_dir = ep / "build" / "scenes"
    seg_dir.mkdir(parents=True, exist_ok=True)
    state_path = seg_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    ids = [b["id"] for b in timing.data["beats"]]
    unknown = set(beats or []) - set(ids)
    if unknown:
        raise ValueError(f"no such beats: {', '.join(sorted(unknown))}")
    edges = [timing.frame(b["start"]) for b in timing.data["beats"]] + [timing.n_frames]
    mark = _fingerprint(ep)
    todo = []
    for i, b in enumerate(ids):
        span = [edges[i], edges[i + 1]]
        old = state.get(b)
        exists = (seg_dir / f"{b}.mp4").exists() and old and old["frames"] == span
        if not exists or (b in beats if beats else old["mark"] != mark):
            todo.append((b, span))
    log(f"rendering {', '.join(b for b, _ in todo) or 'nothing new'}")
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        jobs = {b: pool.submit(_render_range, str(ep), *span, str(seg_dir / f"{b}.mp4"))
                for b, span in sorted(todo, key=lambda x: x[1][0] - x[1][1])}
        for b, span in todo:
            jobs[b].result()
            state[b] = {"frames": span, "mark": mark}
            state_path.write_text(json.dumps(state, indent=1))
            log(f"  {b}: {span[1] - span[0]} frames")
    listing = seg_dir / "list.txt"
    listing.write_text("".join(f"file '{b}.mp4'\n" for b in ids))
    out = ep / "build" / f"{ep.name}.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing)]
    if timing.data["audio"]:
        cmd += ["-i", str(ep / "build" / timing.data["audio"]), "-map", "0:v", "-map", "1:a",
                "-c:a", "aac", "-b:a", "192k", "-ac", "2"]
    subprocess.run(cmd + ["-c:v", "copy", "-movflags", "+faststart", str(out)], check=True)
    log(f"done: {timing.duration:.2f} s -> {out}")
    return out
