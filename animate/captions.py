"""Always-on captions: cream words, the spoken one in gold."""
from __future__ import annotations

from .draw import Canvas, text_width
from .style import CAPTION_SIZE, CAPTION_Y, CREAM, GOLD, W


def line_of_words(c: Canvas, words: list[dict], t: float, y: float, size: float, max_width: float = 940) -> None:
    gap = text_width(" ", size)
    widths = [text_width(w["text"], size) for w in words]
    total = sum(widths) + gap * (len(words) - 1)
    if total > max_width:
        return line_of_words(c, words, t, y, size * max_width / total - 0.5, max_width)
    spoken = max((i for i, w in enumerate(words) if w["start"] <= t), default=-1)
    x = (W - total) / 2
    c.text((x, y), " ".join(w["text"] for w in words), size, c.bg, anchor="ls", halo=14)
    for i, (w, wd) in enumerate(zip(words, widths)):
        c.text((x, y), w["text"], size, GOLD if i == spoken else CREAM, anchor="ls")
        x += wd + gap


def draw_caption(c: Canvas, timing, t: float) -> None:
    cap, _ = timing.caption_at(t)
    if cap:
        line_of_words(c, cap["words"], t, CAPTION_Y, CAPTION_SIZE)
