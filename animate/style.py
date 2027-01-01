"""The series look: palette, fonts, sizes and easing. Values come from the project brief."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

W, H = 1080, 1920
SS = 2  # frames are drawn this many times larger, then shrunk for smooth edges

BG = (0x1C, 0x28, 0x32)
CREAM = (0xEC, 0xE4, 0xD4)
SAGE = (0x70, 0x8C, 0x8C)
PANEL = (0x2C, 0x3C, 0x44)
ORANGE = (0xEE, 0x76, 0x3A)  # arrow f
TEAL = (0x58, 0xC4, 0xB2)  # arrow g
GOLD = (0xF6, 0xB6, 0x54)

LINE = 22  # transit line width
STATION_R = 62
CAPTION_Y = 1440
CAPTION_SIZE = 74

FONTS = Path(__file__).parent / "fonts"


def _font_path(name: str) -> str:
    if name in ("bold", "medium"):
        return str(FONTS / f"InterDisplay-{name.capitalize()}.otf")
    import matplotlib
    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / f"{name}.ttf")


@lru_cache(maxsize=512)
def font(name: str, px: int) -> ImageFont.FreeTypeFont:
    """`bold`/`medium` = Inter Display; `cmmi10`, `cmr10`, `cmsy10` = Computer Modern."""
    return ImageFont.truetype(_font_path(name), px)


def mix(a: tuple, b: tuple, k: float) -> tuple:
    k = min(1.0, max(0.0, k))
    return tuple(round(x + (y - x) * k) for x, y in zip(a, b))


def lerp(a, b, k):
    return a + (b - a) * k


def ramp(t: float, start: float, dur: float) -> float:
    """0 before `start`, 1 after `start + dur`, linear between."""
    return min(1.0, max(0.0, (t - start) / dur))


def smooth(t: float, start: float, dur: float) -> float:
    k = ramp(t, start, dur)
    return k * k * k * (k * (6 * k - 15) + 10)


def pop(t: float, start: float, dur: float = 0.4) -> float:
    """0 to 1 with a small overshoot, for things that appear."""
    k = ramp(t, start, dur)
    return 0.0 if k <= 0 else 1 + 2.4 * (k - 1) ** 3 + 1.4 * (k - 1) ** 2


def bump(t: float, start: float, dur: float = 0.6) -> float:
    """0 up to 1 and back to 0, for a pulse."""
    k = ramp(t, start, dur)
    return 4 * k * (1 - k)


def window(t: float, start: float, end: float, fade: float = 0.3) -> float:
    """1 between start and end, fading in from `start` and out to `end`."""
    return smooth(t, start, fade) * (1 - smooth(t, end - fade, fade))
