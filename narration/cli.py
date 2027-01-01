"""Command line: `narration build episodes/ep01` (see README)."""
from __future__ import annotations

import argparse
import sys

from .pipeline import build
from .script import load_script
from .timing import estimate_words


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="narration", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="process audio (or estimate) and write build/timing.json")
    b.add_argument("episode", help="episode folder containing script.yaml and audio/")
    b.add_argument("--placeholder", action="store_true", help="ignore audio, estimate timing from the text")
    b.add_argument("--no-align", action="store_true", help="skip speech recognition; spread words over each clip")
    b.add_argument("--model", default=None, help="faster-whisper model (default small.en; base.en is faster)")
    b.add_argument("--lufs", type=float, default=-14.0, help="loudness target (default -14 LUFS for shorts)")
    t = sub.add_parser("tts", help="generate per-beat voiceover (Qwen3-TTS by default) into audio/")
    t.add_argument("episode")
    t.add_argument("--beats", help="comma-separated beat ids to (re)generate, e.g. b3,b5")
    t.add_argument("--force", action="store_true", help="regenerate every beat even if its text is unchanged")
    t.add_argument("--takes", type=int, default=1, help="takes per beat; the best-scoring one is kept")
    t.add_argument("--retries", type=int, default=2, help="extra takes when the best one skips words")
    t.add_argument("--no-check", action="store_true", help="skip transcribing takes back to score them")
    t.add_argument("--device", default=None, help="cuda, cpu, mps (default: auto)")
    t.add_argument("--then-build", action="store_true", help="run `build` afterwards")
    t.add_argument("--model", default=None, help="faster-whisper model for checking/aligning")
    k = sub.add_parser("time", help="write build/timing.json for a finished voiceover track (needs pocketsphinx)")
    k.add_argument("episode")
    k.add_argument("--track", required=True, help="the full voiceover, with its pauses between beats")
    s = sub.add_parser("script", help="print the beats and estimated read-aloud length")
    s.add_argument("episode")
    a = p.parse_args(argv)

    if a.cmd == "build":
        build(a.episode, placeholder=a.placeholder, align=not a.no_align, model=a.model, target_lufs=a.lufs)
    elif a.cmd == "tts":
        from .tts import generate
        generate(a.episode, only=a.beats.split(",") if a.beats else None, force=a.force, takes=a.takes,
                 retries=a.retries, check=not a.no_check, device=a.device, whisper_model=a.model)
        if a.then_build:
            build(a.episode, model=a.model)
    elif a.cmd == "time":
        from .track import time_track
        time_track(a.episode, a.track)
    elif a.cmd == "script":
        from pathlib import Path

        from .lexicon import Lexicon
        from .script import project_root
        sc = load_script(a.episode)
        lex_path = project_root(Path(a.episode)) / "lexicon.yaml"
        lex = Lexicon.load(lex_path) if lex_path.exists() else None
        total = 0.0
        for beat in sc.beats:
            words, marks = beat.tokens()
            _, d = estimate_words(words)
            total += d
            m = f"  marks: {', '.join(marks)}" if marks else ""
            print(f"{beat.id:>4}  ~{d:4.1f}s  {beat.spoken}{m}")
            if lex is not None:
                said = beat.say or lex.apply(beat.spoken)
                if said != beat.spoken:
                    print(f"{'':>4}  voice says: {said}")
        print(f"total speech ~{total:.1f}s across {len(sc.beats)} beats")
    return 0


def run() -> int:
    try:
        return main()
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(run())
