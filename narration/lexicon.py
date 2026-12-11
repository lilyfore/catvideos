"""Rewrite narration into what the TTS voice should say, using lexicon.yaml."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

_TOKEN = re.compile(r"(\s+)")
_EDGE = re.compile(r"^([\"'“‘(\[]*)(.*?)([\"'”’)\].,!?;:—–]*)$")


class Lexicon:
    def __init__(self, exact: dict[str, str] | None = None, words: dict[str, str] | None = None):
        self.exact = dict(exact or {})
        self.words = {k.lower(): v for k, v in (words or {}).items()}

    @classmethod
    def load(cls, path: str | Path | None) -> "Lexicon":
        if not path or not Path(path).exists():
            return cls()
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls({str(k): str(v) for k, v in (data.get("exact") or {}).items()},
                   {str(k): str(v) for k, v in (data.get("words") or {}).items()})

    def _word(self, core: str) -> str:
        if core in self.exact:
            return self.exact[core]
        return self.words.get(core.lower(), core)

    def apply(self, text: str) -> str:
        out = []
        sentence_start = True
        for piece in _TOKEN.split(text):
            if not piece or piece.isspace():
                out.append(piece)
                continue
            starts, sentence_start = sentence_start, piece.endswith((".", "?", "!", ".\"", "?\"", "!\""))
            if starts and len(piece.strip("\"'“(")) == 1:  # "A whole space": the article, not the letter
                out.append(piece)
                continue
            if piece in self.exact or piece.lower() in self.words:  # e.g. ".docx" whose dot is part of it
                out.append(self._word(piece))
                continue
            m = _EDGE.match(piece)
            pre, core, post = m.groups() if m else ("", piece, "")
            out.append(pre + self._word(core) + post)
        return "".join(out)
