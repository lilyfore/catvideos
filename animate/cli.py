"""Command line: `animate render episodes/ep01` (see animate/README.md)."""
from __future__ import annotations

import argparse
import sys

from .render import render, stills


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="animate", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render the episode to build/<episode>.mp4")
    r.add_argument("episode")
    r.add_argument("--beats", help="comma-separated beats to re-render, e.g. b3,b6; the others are reused")
    r.add_argument("--workers", type=int, default=None, help="beats rendered at once (default: CPU count)")
    s = sub.add_parser("still", help="save single frames to build/stills/")
    s.add_argument("episode")
    s.add_argument("times", nargs="+", type=float, help="seconds")
    a = p.parse_args(argv)
    if a.cmd == "render":
        render(a.episode, a.beats.split(",") if a.beats else None, a.workers)
    else:
        for path in stills(a.episode, a.times):
            print(path)
    return 0


def run() -> None:
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run()
