"""Episode scripts: a list of beats, each a narration line plus what is on screen.

Narration may contain sync marks like ``{shrink}``. Marks are not spoken; each one
gets the time at which the next word starts, so visuals can lock to a word.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MARK_RE = re.compile(r"\{([A-Za-z0-9_\-]+)\}")
WORD_RE = re.compile(r"\S+")


@dataclass
class Beat:
    id: str
    index: int
    narration: str  # raw text, may contain {marks}
    on_screen: str = ""
    say: str | None = None  # exact text for the TTS voice, overriding the lexicon

    @property
    def spoken(self) -> str:
        """Narration with marks removed, whitespace collapsed."""
        return " ".join(MARK_RE.sub(" ", self.narration).split())

    def tokens(self) -> tuple[list[str], dict[str, int]]:
        """Display words (with punctuation) and mark -> index of the word that follows it."""
        words: list[str] = []
        marks: dict[str, int] = {}
        for piece in re.split(r"(\{[A-Za-z0-9_\-]+\})", self.narration):
            m = MARK_RE.fullmatch(piece)
            if m:
                marks[m.group(1)] = len(words)
            else:
                words.extend(WORD_RE.findall(piece))
        return words, marks


@dataclass
class Padding:
    lead_in: float = 0.3
    between_beats: float = 0.35
    tail: float = 0.8


@dataclass
class TtsSettings:
    engine: str = "qwen3"  # "qwen3" (Qwen3-TTS, Apache 2.0) or "f5" (F5-TTS, non-commercial weights)
    model: str | None = None  # engine-specific model id; None = the engine's default
    voice: str = "default"  # folder under voices/
    language: str = "English"
    seed: int | None = None  # fixed seed for the first take; None = random
    temperature: float | None = None  # qwen3 sampling; None = the model's default
    speed: float = 1.0  # f5 only
    nfe_step: int = 32  # f5 only: sampling steps
    cfg_strength: float = 2.0  # f5 only


@dataclass
class Script:
    episode: int | str
    title: str
    beats: list[Beat]
    padding: Padding = field(default_factory=Padding)
    fps: int = 30
    tts: TtsSettings = field(default_factory=TtsSettings)
    path: Path | None = None


def load_script(path: str | Path) -> Script:
    path = Path(path)
    if path.is_dir():
        path = path / "script.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    beats = []
    for i, b in enumerate(data["beats"]):
        beats.append(Beat(id=str(b.get("id", f"b{i + 1}")), index=i,
                          narration=b["narration"].strip(), on_screen=b.get("on_screen", ""),
                          say=b.get("say")))
    ids = [b.id for b in beats]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate beat ids in {path}")
    pad = Padding(**(data.get("padding") or {}))
    tts = TtsSettings(**(data.get("tts") or {}))
    return Script(episode=data.get("episode", ""), title=data.get("title", ""), beats=beats,
                  padding=pad, fps=int(data.get("fps", 30)), tts=tts, path=path)


def project_root(start: Path) -> Path:
    """Nearest folder above `start` holding lexicon.yaml or voices/ (falls back to start's grandparent)."""
    start = start.resolve()
    for d in [start, *start.parents]:
        if (d / "lexicon.yaml").exists() or (d / "voices").is_dir():
            return d
    return start.parent.parent
