"""Drawing helpers on a supersampled Pillow canvas. All coordinates are 1080x1920 frame pixels.

Everything sits on a flat background, so fades blend the color toward the background instead of
using alpha; that keeps a full frame fast enough to render on a CPU.
"""
from __future__ import annotations

import math

from PIL import Image, ImageDraw

from .style import BG, CREAM, H, LINE, SS, W, font, mix

Point = tuple[float, float]


def route(p: Point, q: Point, first: str = "h", cut: float = 0.6, radius: float = 40) -> list[Point]:
    """Transit-map path from p to q: leave along `first` ("h"/"v"), turn at 45 degrees, arrive on the other axis."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    c = min(abs(dx), abs(dy)) * cut
    if c < 1:
        return [p, q]
    sx, sy = math.copysign(c, dx), math.copysign(c, dy)
    pts = ([p, (q[0] - sx, p[1]), (q[0], p[1] + sy), q] if first == "h"
           else [p, (p[0], q[1] - sy), (p[0] + sx, q[1]), q])
    return _round_corners(pts, radius)


def _round_corners(pts: list[Point], radius: float) -> list[Point]:
    out = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        la, lc = math.dist(a, b), math.dist(b, c)
        r = min(radius, la / 2, lc / 2)
        if r < 1:
            out.append(b)
            continue
        s = (b[0] + (a[0] - b[0]) * r / la, b[1] + (a[1] - b[1]) * r / la)
        e = (b[0] + (c[0] - b[0]) * r / lc, b[1] + (c[1] - b[1]) * r / lc)
        for i in range(9):
            k = i / 8
            out.append(tuple((1 - k) ** 2 * s[j] + 2 * k * (1 - k) * b[j] + k * k * e[j] for j in (0, 1)))
    out.append(pts[-1])
    return out


def length(path: list[Point]) -> float:
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def point_at(path: list[Point], d: float) -> tuple[Point, Point]:
    """(position, unit direction) at distance d along the path."""
    d = max(0.0, d)
    for a, b in zip(path, path[1:]):
        seg = math.dist(a, b)
        if seg > 0 and d <= seg:
            k = d / seg
            return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k), ((b[0] - a[0]) / seg, (b[1] - a[1]) / seg)
        d -= seg
    a, b = path[-2], path[-1]
    seg = math.dist(a, b) or 1
    return b, ((b[0] - a[0]) / seg, (b[1] - a[1]) / seg)


def section(path: list[Point], d0: float, d1: float) -> list[Point]:
    """The part of the path between two distances."""
    out, d = [point_at(path, d0)[0]], 0.0
    for a, b in zip(path, path[1:]):
        d += math.dist(a, b)
        if d0 < d < d1:
            out.append(b)
    out.append(point_at(path, d1)[0])
    return out


class Canvas:
    def __init__(self, bg=BG):
        self.img = Image.new("RGB", (W * SS, H * SS), bg)
        self.d = ImageDraw.Draw(self.img)
        self.bg = bg

    def finish(self) -> Image.Image:
        return self.img.reduce(SS)

    # shapes
    def stroke(self, pts: list[Point], width: float, color) -> None:
        """Round-capped, round-jointed line."""
        w = width * SS
        q = [(x * SS, y * SS) for x, y in pts]
        r = w / 2
        for a, b in zip(q, q[1:]):
            n = math.dist(a, b)
            if n < 0.01:
                continue
            nx, ny = -(b[1] - a[1]) / n * r, (b[0] - a[0]) / n * r
            self.d.polygon([(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
                            (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)], fill=color)
        if w > 3:
            for x, y in q:
                self.d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    def dot(self, p: Point, r: float, color) -> None:
        if r > 0:
            x, y, r = p[0] * SS, p[1] * SS, r * SS
            self.d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    def ring(self, p: Point, r: float, width: float, color) -> None:
        if r > 0 and width > 0:
            x, y, r = p[0] * SS, p[1] * SS, r * SS
            self.d.ellipse((x - r, y - r, x + r, y + r), outline=color, width=max(1, round(width * SS)))

    def station(self, p: Point, r: float, shape: str = "circle", color=CREAM, fill=None, width: float | None = None):
        """Outlined station: the object. `r` is the outer radius of the circle; other shapes match its weight."""
        if r < 1:
            return
        fill = fill or self.bg
        w = width if width is not None else r * 0.2
        if shape == "circle":
            self.dot(p, r, color)
            self.dot(p, r - w, fill)
            return
        k = {"square": 0.90, "triangle": 1.28}[shape]
        n, turn = {"square": (4, math.pi / 4), "triangle": (3, -math.pi / 2)}[shape]
        rad = r * k * (math.sqrt(2) if shape == "square" else 1)
        cy = p[1] + (r * 0.16 if shape == "triangle" else 0)
        pts = [(p[0] + (rad - w) * math.cos(turn + i * 2 * math.pi / n),
                cy + (rad - w) * math.sin(turn + i * 2 * math.pi / n)) for i in range(n)]
        self.d.polygon([(x * SS, y * SS) for x, y in pts], fill=fill)
        self.stroke(pts + [pts[0]], w, color)

    def arrow(self, path: list[Point], color, grow: float = 1.0, head: float = 1.0, width: float = LINE,
              start_gap: float = 0, end_gap: float = 84) -> None:
        """A line along `path`. `grow` draws it in; `head` 0..1 pulls the end back and adds the arrowhead."""
        if grow <= 0:
            return
        total = length(path)
        hl = width * 1.9 * head
        tip = total - end_gap * head
        end = start_gap + (tip - hl - start_gap) * grow
        if end <= start_gap:
            return
        self.stroke(section(path, start_gap, end), width, color)
        if head > 0.02 and grow > 0.05:
            p, (dx, dy) = point_at(path, end)
            hw = width * 1.25 * head
            a = [(p[0] + dx * hl, p[1] + dy * hl), (p[0] - dy * hw, p[1] + dx * hw), (p[0] + dy * hw, p[1] - dx * hw)]
            self.d.polygon([(x * SS, y * SS) for x, y in a], fill=color)
            self.stroke(a + [a[0]], width * 0.34, color)

    def train(self, path: list[Point], d: float, scale: float = 1.0, color=CREAM) -> None:
        """A short rounded carriage centered `d` along the path; it bends with the line."""
        half = 30 * scale
        self.stroke(section(path, d - half, d + half), 54 * scale, self.bg)
        self.stroke(section(path, d - half, d + half), 44 * scale, color)
        for k in (-26, 0, 26):
            self.dot(point_at(path, d + k * scale)[0], 7.5 * scale, self.bg)

    # text
    def text(self, p: Point, s: str, size: float, color=CREAM, alpha: float = 1.0, face: str = "bold",
             anchor: str = "mm", halo: float = 0) -> None:
        """`halo` clears that many pixels of background around the letters, for text over a busy picture."""
        if alpha <= 0.01 or size < 2 or not s:
            return
        self.d.text((p[0] * SS, p[1] * SS), s, font=font(face, round(size * SS)), fill=mix(self.bg, color, alpha),
                    anchor=anchor, stroke_width=round(halo * SS), stroke_fill=self.bg)

    def math(self, x: float, baseline: float, parts: list[tuple[str, tuple, float]], size: float) -> float:
        """Typeset (symbol, color, alpha) parts in Computer Modern from `x`; returns the right edge.
        Letters are italic, "→" and ":" get the spacing LaTeX gives a relation."""
        for s, color, alpha in parts:
            face, glyph, pad = ("cmsy10", "!", 0.28) if s == "→" else (
                ("cmr10", s, 0.28) if s in ":=" else ("cmmi10", s, 0.0))
            x += pad * size
            self.text((x, baseline), glyph, size, color, alpha, face, "ls")
            x += text_width(glyph, size, face) + pad * size
        return x

    def pill(self, p: Point, s: str, size: float = 50, scale: float = 1.0, fill=CREAM, color=BG,
             width: float | None = None) -> None:
        if scale <= 0.05:
            return
        h = size * 1.7 * scale
        w = (width or text_width(s, size) + size * 1.3) * scale
        x0, y0, x1, y1 = p[0] - w / 2, p[1] - h / 2, p[0] + w / 2, p[1] + h / 2
        self.d.rounded_rectangle((x0 * SS, y0 * SS, x1 * SS, y1 * SS), h / 2 * SS, fill=fill)
        self.d.text((p[0] * SS, p[1] * SS), s, font=font("bold", round(size * scale * SS)), fill=color, anchor="mm")


def text_width(s: str, size: float, face: str = "bold") -> float:
    return font(face, round(size * SS)).getlength(s) / SS


def math_width(symbols: list[str], size: float) -> float:
    return sum(text_width("!" if s == "→" else s, size, "cmsy10" if s == "→" else "cmr10" if s in ":=" else "cmmi10")
               + (0.56 * size if s in "→:=" else 0) for s in symbols)
