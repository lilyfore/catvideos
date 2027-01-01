"""Episode 1, "Math from a bird's-eye view". One continuous picture: a vector on a grid, the grid
shrinking into a station, the station on a map, and three stations of that map becoming A, B and C."""
from __future__ import annotations

import math

from PIL import Image, ImageDraw

from animate.captions import draw_caption, line_of_words
from animate.draw import Canvas, length, math_width, route, section
from animate.style import (BG, CREAM, GOLD, LINE, ORANGE, PANEL, SAGE, SS, STATION_R, TEAL, bump, lerp, mix, pop,
                           ramp, smooth, window)

CENTER = (540, 740)
TITLE_Y = 250

# the diagram that stays on screen from beat 4 on
DIAGRAM = {"A": (240, 490), "B": (800, 840), "C": (290, 1110)}
SHAPE = {"A": "circle", "B": "square", "C": "triangle"}

# the bigger map of beat 3: name -> (position, shape)
MAP = {"A": ((270, 560), "circle"), "B": ((700, 740), "square"), "C": ((400, 1060), "triangle"),
       "D": ((860, 420), "circle"), "E": ((140, 860), "square"), "F": ((900, 960), "circle"),
       "G": ((680, 1190), "triangle"), "H": ((560, 410), "triangle"), "I": ((170, 1210), "circle")}
MAP_LINES = [("A", "B", "h", ORANGE), ("B", "C", "v", TEAL), ("H", "D", "h", GOLD), ("D", "F", "v", GOLD),
             ("E", "A", "v", SAGE), ("C", "I", "h", SAGE), ("F", "G", "v", GOLD), ("G", "C", "h", SAGE),
             ("H", "A", "h", SAGE)]

EXAMPLES = [  # tab, mark, station names, arrow word
    ("Cities", "cities", ("Lima", "Paris", "Tokyo"), "flight"),
    ("Files", "files", (".docx", ".pdf", ".png"), "converter"),
    ("People", "people", ("Ana", "Ben", "Cleo"), "knows"),
]

VECTORS = [(3, 2), (-2, 3), (-4, -1), (1, -3), (4, -3), (-3, -4), (2, 5), (-5, 3), (5, 1), (-1, -5), (-1, 5), (0, 2)]


def draw(c: Canvas, t: float, T) -> None:
    if t < T.beat("b3")["start"] + 0.01:
        grid_world(c, t, T)
    else:
        map_world(c, t, T)
    hook = T.beat("b1")["words"][:6]
    hook_end = hook[-1]["end"] + 0.25
    if t < hook_end:  # the opening line is the caption, set large at the top
        y = lerp(TITLE_Y, TITLE_Y - 30, smooth(t, hook_end - 0.2, 0.2))
        line_of_words(c, hook[:3], t, y, 112)
        line_of_words(c, hook[3:], t, y + 124, 112)
    else:
        draw_caption(c, T, t)


# beats 1 and 2 -------------------------------------------------------------------------------

def grid_world(c: Canvas, t: float, T) -> None:
    mark = T.mark
    t_number, t_point = T.word("b1", "number")["start"], T.word("b1", "point")["start"]
    t_one_point = T.word("b1", "one", 1)["start"]
    t_vec, t_zoom = mark("vector"), mark("zoom")
    t_shrink, t_dot = T.word("b2", "shrinks")["start"], T.word("b2", "dot")["start"]

    # camera: a slow push in, the zoom out, then the collapse into a station
    log_s = math.log(215) + 0.10 * ramp(t, 0, t_zoom)
    log_s = lerp(log_s, math.log(70), smooth(t, t_zoom, 2.3))
    scale = math.exp(log_s)
    world_r = 6.2
    shrink = smooth(t, t_shrink, t_dot + 0.15 - t_shrink)
    r_now = world_r * scale
    r_end = STATION_R
    r = math.exp(lerp(math.log(r_now), math.log(r_end), shrink))
    scale *= r / r_now
    pull = smooth(t, t_zoom, 2.3)
    focus = (lerp(1.55, 0, pull), lerp(1.0, 0, pull))  # world point at the frame center
    ox, oy = CENTER[0] - focus[0] * scale, CENTER[1] + focus[1] * scale

    def at(x, y):
        return ox + x * scale, oy - y * scale

    line_w = max(1.2, 4 * min(1, scale / 90))
    detail = 1 - smooth(t, t_dot - 0.35, 0.5) * 0.35
    n = 8
    for i in range(-n, n + 1):
        col = mix(BG, SAGE if i == 0 else PANEL, detail)
        w = line_w * (1.5 if i == 0 else 1)
        c.stroke([at(i, -n), at(i, n)], w, col)
        c.stroke([at(-n, i), at(n, i)], w, col)

    # every point, every vector
    pts_on = smooth(t, t_zoom + 0.5, 1.2)
    p_pulse = bump(t, T.word("b2", "point")["start"] - 0.15, 0.7)
    v_pulse = bump(t, T.word("b2", "vector")["start"] - 0.15, 0.7)
    if pts_on > 0:
        for x in range(-6, 7):
            for y in range(-6, 7):
                if x * x + y * y < 36:
                    c.dot(at(x, y), scale * (0.07 + 0.07 * p_pulse), mix(BG, mix(SAGE, CREAM, p_pulse), pts_on))
    thick = max(2.0, min(20, scale * 0.085))
    for i, v in enumerate(VECTORS[1:]):
        g = smooth(t, t_zoom + 0.7 + 0.1 * i, 0.6)
        if g > 0:
            col = mix(mix(BG, GOLD, 0.55), GOLD, v_pulse)
            vector(c, at(0, 0), at(v[0] * g, v[1] * g), thick * (0.8 + 0.35 * v_pulse), col)

    # one number, one point, one vector
    slide = lerp(0.35, 3, smooth(t, -0.5, t_number + 0.5))
    rise = smooth(t, t_one_point, 0.5)
    tip = (slide, 2 * rise)
    num_a = window(t, 0.0, t_one_point + 0.25, 0.2) if t > 0.2 else 1
    pulse = bump(t, t_number, 0.5) + bump(t, t_point, 0.5)
    if t < t_zoom:
        for i in range(0, 4):
            c.text((at(i, 0)[0], at(i, 0)[1] + 62), str(i), 48, SAGE, num_a * (1 if abs(i - slide) > 0.45 else 0))
        c.text((at(slide, 0)[0], at(slide, 0)[1] + 66), f"{slide:.1f}" if slide < 2.995 else "3",
               62 + 26 * bump(t, t_number, 0.5), GOLD, num_a)
    guide = rise * (1 - smooth(t, t_vec, 0.4))
    if guide > 0:
        for a, b in ((at(3, 0), at(*tip)), (at(0, 2 * rise), at(*tip))):
            dashed(c, a, b, mix(BG, SAGE, guide))
        c.text((at(*tip)[0] + 20, at(*tip)[1] - 70), "(3, 2)", 62, GOLD, guide * ramp(t, t_point, 0.2))
    grow = smooth(t, t_vec, 0.55)
    if grow > 0:
        vector(c, at(0, 0), at(3 * grow, 2 * grow), thick, GOLD)
    dot_a = 1 - smooth(t, t_vec + 0.25, 0.3)
    if dot_a > 0:
        c.dot(at(*tip), (24 + 12 * pulse) * dot_a, GOLD)

    # the station closing in around the space
    if t > t_zoom:
        rim = lerp(9, STATION_R * 0.2, shrink)
        outside(c, CENTER, r)
        c.ring(CENTER, r + 0.5, rim, CREAM)
        c.ring(CENTER, r + 90 * ramp(t, t_dot + 0.1, 0.5), 6 * (1 - ramp(t, t_dot + 0.1, 0.5)) * (t > t_dot + 0.1), CREAM)


def outside(c: Canvas, p, r: float) -> None:
    """Paint the background everywhere except inside the circle."""
    if r > 1400:
        return
    mask = Image.new("L", c.img.size, 255)
    x, y, rr = p[0] * SS, p[1] * SS, r * SS
    ImageDraw.Draw(mask).ellipse((x - rr, y - rr, x + rr, y + rr), fill=0)
    c.img.paste(BG, (0, 0), mask)


def vector(c: Canvas, a, b, width: float, color) -> None:
    n = math.dist(a, b)
    if n < 2:
        return
    dx, dy = (b[0] - a[0]) / n, (b[1] - a[1]) / n
    hl = min(width * 2.6, n * 0.7)
    hw = hl * 0.52
    base = (b[0] - dx * hl, b[1] - dy * hl)
    c.stroke([a, base], width, color)
    c.d.polygon([(x * SS, y * SS) for x, y in
                 (b, (base[0] - dy * hw, base[1] + dx * hw), (base[0] + dy * hw, base[1] - dx * hw))], fill=color)


def dashed(c: Canvas, a, b, color, dash: float = 18, width: float = 5) -> None:
    n = math.dist(a, b)
    for i in range(int(n // (2 * dash)) + 1):
        d0, d1 = i * 2 * dash, min(n, i * 2 * dash + dash)
        if d1 > d0:
            c.stroke([tuple(lerp(a[j], b[j], d / n) for j in (0, 1)) for d in (d0, d1)], width, color)


# beats 3 to 8 --------------------------------------------------------------------------------

def map_world(c: Canvas, t: float, T) -> None:
    mark = T.mark
    b4, b5, b6, b7, b8 = (T.beat(b)["start"] for b in ("b4", "b5", "b6", "b7", "b8"))
    t_map, t_inside = mark("map"), T.word("b3", "inside")["start"]
    t_obj, t_mor, t_arr = mark("objects"), mark("morphisms"), mark("arrows")
    t_shape, t_two = mark("shape"), mark("two")

    pull = smooth(t, t_map - 0.35, 1.5)  # station at the center -> full map
    focus = smooth(t, b4 - 0.1, 1.0)  # map -> the three-station diagram
    pos, rad = {}, {}
    for i, (k, (m, _)) in enumerate(MAP.items()):
        a = MAP["A"][0]
        near = tuple(CENTER[j] + (m[j] - a[j]) * 2.4 for j in (0, 1))
        p = tuple(lerp(near[j], m[j], pull) for j in (0, 1))
        if k in DIAGRAM:
            p = tuple(lerp(p[j], DIAGRAM[k][j], focus) for j in (0, 1))
            rad[k] = lerp(lerp(STATION_R, 46, pull), STATION_R, focus)
        else:
            out = tuple(540 + (p[0] - 540) * 1.7 if j == 0 else 800 + (p[1] - 800) * 1.7 for j in (0, 1))
            p = tuple(lerp(p[j], out[j], focus) for j in (0, 1))
            rad[k] = 46 * (1 - focus)
        if k != "A":
            rad[k] *= pop(t, t_map + 0.1 + 0.17 * i, 0.45)
        pos[k] = p

    # lines
    dim = smooth(t, b5 - 0.1, 0.4) * (1 - smooth(t, b6 - 0.1, 0.4)) * 0.72  # beat 5 is about f only
    head = pop(t, t_mor - 0.1, 0.45)
    width = lerp(15, LINE, focus)
    paths = {}
    order = sorted(range(len(MAP_LINES)), key=lambda i: MAP_LINES[i][0] in "AB" and MAP_LINES[i][1] in "BC")
    for n, i in enumerate(order):
        a, b, first, color = MAP_LINES[i]
        main = (a, b) in (("A", "B"), ("B", "C"))
        path = route(pos[a], pos[b], first)
        start = T.word("b3", "it", 1)["start"] - 0.05 + 0.08 * i
        grow = smooth(t, start, 0.55)
        if main:
            paths["f" if a == "A" else "g"] = path
            k = dim if b == "C" else 0
            c.arrow(path, mix(color, BG, k), grow, head, width, end_gap=(STATION_R + 24))
        elif focus < 0.98 and grow > 0:
            c.arrow(path, mix(color, BG, smooth(t, b4 - 0.1, 0.6)), grow, 0, width)

    # a lit section running along the lines: "connections", the shared shape, and the pull towards g
    glows = [("f", T.word("b4", "connections")["start"], 0.9), ("g", T.word("b4", "connections")["start"] + 0.35, 0.9),
             ("f", t_shape, 0.9), ("g", t_shape + 0.75, 0.9)]
    for name, start, dur in glows:
        k = ramp(t, start, dur)
        if 0 < k < 1:
            comet(c, paths[name], k, ORANGE if name == "f" else TEAL)
    if t > t_two - 0.1:  # the teal line glows for the cliffhanger
        g = smooth(t, t_two - 0.1, 0.3) * (0.72 + 0.28 * math.cos((t - t_two) * 5.2))
        lit = section(paths["g"], STATION_R, length(paths["g"]) - STATION_R - 50)
        for w, k in ((92, 0.10), (76, 0.18), (60, 0.28), (44, 0.42)):
            c.stroke(lit, w, mix(BG, TEAL, k * g))
        c.arrow(paths["g"], mix(TEAL, CREAM, 0.35 * g), 1, 1, LINE, end_gap=STATION_R + 24)

    # trains
    f_len = length(paths["f"])
    ride = (mark("f") - 0.1, T.word("b5", "B")["start"] + 0.35)
    if ride[0] < t < ride[1] + 0.3:
        k = smooth(t, ride[0], ride[1] - ride[0])
        c.train(paths["f"], lerp(0, f_len, k))

    # stations
    beat5 = {"A": bump(t, T.word("b5", "start")["start"], 0.7), "B": bump(t, T.word("b5", "end")["start"], 0.7), "C": 0}
    for i, (k, (_, shape)) in enumerate(MAP.items()):
        r = rad[k]
        if r < 1:
            continue
        if k not in DIAGRAM:
            c.station(pos[k], r, shape, mix(CREAM, BG, smooth(t, b4, 0.5)))
            continue
        things = bump(t, T.word("b4", "things")["start"], 0.6) + bump(t, t_obj, 0.6)
        shaped = bump(t, t_shape + 0.1 + 0.75 * "ABC".index(k), 0.6)
        r *= 1 + 0.13 * (things + shaped) + 0.16 * beat5[k] + 0.08 * bump(t, T.word("b6", "objects")["start"], 0.6)
        col = mix(CREAM, GOLD, beat5[k])
        if k == "C":
            col = mix(col, BG, dim)
        c.station(pos[k], r, shape, col)
        if beat5[k] > 0:
            start = T.word("b5", "start" if k == "A" else "end")["start"]
            q = ramp(t, start, 0.7)
            c.ring(pos[k], r + 20 + 50 * q, 7 * (1 - q), GOLD)

    # the space is still in there, until "it doesn't look inside the dots"
    inner = 1 - smooth(t, t_inside - 0.1, 0.6)
    if inner > 0:
        space_inside(c, pos["A"], rad["A"], inner)

    # beat 3: the name of the subject
    t_cat = T.word("b3", "category")["start"]
    a = window(t, t_cat - 0.05, b4 + 0.15, 0.3)
    c.text((540, TITLE_Y + 12 * (1 - a)), "Category theory", 100, CREAM, a)

    # every episode ends on one diagram worth a screenshot
    a = window(t, t_shape - 0.1, b8 + 0.15, 0.3)
    c.text((540, TITLE_Y), "Diagram of the day", 64, SAGE, a, "medium")

    labels(c, t, T, pos)

    if t > b8:  # the train comes into B and stops short of the next line
        k = smooth(t, b8 + 0.15, 1.75)
        c.train(paths["f"], lerp(STATION_R + 60, f_len - STATION_R - 48, k), pop(t, b8 + 0.05, 0.35))
        a = smooth(t, b8 + 0.25, 0.3)
        c.text((540, TITLE_Y - 40), "Next time", 54, SAGE, a, "medium")
        a = smooth(t, t_two - 0.05, 0.3)
        c.text((540, TITLE_Y + 50), "Two arrows in a row?", 84, CREAM, a)


def comet(c: Canvas, path, k: float, color) -> None:
    n = length(path) - STATION_R - 60
    mid = lerp(STATION_R, n + 120, k)
    d0, d1 = max(STATION_R, mid - 130), min(n, mid)
    if d1 > d0:
        c.stroke(section(path, d0, d1), LINE + 12, mix(color, CREAM, 0.25))
        c.stroke(section(path, max(d0, mid - 70), d1), LINE + 2, CREAM) if d1 > max(d0, mid - 70) else None


def space_inside(c: Canvas, p, r: float, a: float) -> None:
    """The little grid and vectors inside the first station, matching the end of beat 2."""
    s, rr = r / 6.2, r * 0.8
    for i in range(-5, 6):
        h = math.sqrt(max(0, (rr / s) ** 2 - i * i)) * s
        if h > 0:
            col = mix(BG, SAGE if i == 0 else PANEL, a * 0.65)
            c.stroke([(p[0] + i * s, p[1] - h), (p[0] + i * s, p[1] + h)], 1.2, col)
            c.stroke([(p[0] - h, p[1] + i * s), (p[0] + h, p[1] + i * s)], 1.2, col)
    for i, v in enumerate(VECTORS):
        k = s * min(1, rr / (math.hypot(*v) * s))
        vector(c, p, (p[0] + v[0] * k, p[1] - v[1] * k), 2.0, mix(BG, GOLD, a * (1 if i == 0 else 0.55)))


def labels(c: Canvas, t: float, T, pos) -> None:
    mark = T.mark
    b5, b6, b7 = (T.beat(b)["start"] for b in ("b5", "b6", "b7"))
    A, B, C = (DIAGRAM[k] for k in "ABC")

    # beat 4: cream pills on thin leaders
    gone = 1 - smooth(t, b5 + 0.45, 0.25)
    for start, text, at, to in ((mark("objects"), "object", (240, 300), (240, A[1] - STATION_R - 12)),
                                (mark("morphisms"), "morphism", (350, 690), (430, A[1] + 20)),
                                (mark("arrows"), "arrow", (350, 796), None)):
        k = pop(t, start - 0.05, 0.35) * gone
        if k > 0.05:
            if to:
                side = 42 if to[1] > at[1] else -42
                tip = tuple(lerp(at[j], to[j], min(1, k)) for j in (0, 1))
                c.stroke([(at[0], at[1] + side * 0.5), tip], 4, CREAM)
                c.dot(tip, 7, CREAM)
            c.pill(at, text, 54, k, fill=ORANGE if text == "arrow" else CREAM)

    # letters inside the stations
    t_any, t_studies = T.word("b6", "anything")["start"], T.word("b7", "studies")["start"]
    for i, k in enumerate("ABC"):
        on = pop(t, mark("arrows") + 0.25 + 0.14 * i, 0.3) if t < t_any else pop(t, t_studies + 0.12 * i, 0.3)
        off = smooth(t, t_any - 0.05 + 0.06 * i, 0.15) if t < t_studies else 0
        y = pos[k][1] + (14 if k == "C" else 0)
        dim = 0.72 * window(t, b5 - 0.1, b6 + 0.3, 0.4) if k == "C" else 0
        size = 64 if k != "C" else 52
        c.text((pos[k][0], y), k, size * on, CREAM, (1 - off) * (1 - dim))
        q = pop(t, t_any + 0.1 + 0.06 * i, 0.3) * (1 - smooth(t, mark("cities") - 0.15, 0.2))
        c.text((pos[k][0], y), "?", size * 1.05 * q, GOLD, min(1, q))

    # the names of the two arrows
    def name(s, at, color, a):
        c.text(at, s, 104, color, a, "cmmi10", "ls")
    f_a = smooth(t, mark("f") - 0.05, 0.2) * (1 - smooth(t, t_any - 0.05, 0.25)) + smooth(t, t_studies, 0.3)
    name("f", (762, 582), ORANGE, f_a)
    name("g", (765, 1126), TEAL, smooth(t, t_studies + 0.15, 0.3))

    # beat 5: f : A -> B
    out = 1 - smooth(t, b6 - 0.05, 0.3)
    if out > 0:
        size = 112
        times = {"f": mark("f"), ":": T.word("b5", "from")["start"], "A": T.word("b5", "A", 1)["start"],
                 "→": T.word("b5", "to")["start"], "B": T.word("b5", "B")["start"]}
        syms = ["f", ":", "A", "→", "B"]
        x = 375 - math_width(syms, size) / 2
        c.math(x, 850, [(s, ORANGE if s in "f→" else CREAM, smooth(t, times[s] - 0.05, 0.2) * out) for s in syms], size)

    # beat 6: tabs, and the same picture with new names
    tab_in = smooth(t, mark("cities") - 0.45, 0.35) * (1 - smooth(t, b7 + 0.15, 0.4))
    if tab_in > 0:
        starts = [mark(m) for _, m, _, _ in EXAMPLES] + [1e9]
        for i, (tab, _, names, verb) in enumerate(EXAMPLES):
            on = smooth(t, starts[i] - 0.1, 0.2) * (1 - smooth(t, starts[i + 1] - 0.1, 0.2))
            c.pill((540 + (i - 1) * 296, 240), tab, 50, 1, mix(BG, mix(PANEL, CREAM, on), tab_in),
                   mix(BG, mix(SAGE, BG, on), tab_in), width=276)
            a = ramp(t, starts[i] - 0.02, 0.15) * (1 - ramp(t, starts[i + 1] - 0.17, 0.15)) * tab_in
            dy = 14 * (1 - smooth(t, starts[i] - 0.02, 0.25))
            c.text((A[0], A[1] - 108 + dy), names[0], 60, CREAM, a)
            c.text((B[0] - 88, B[1] + dy), names[1], 60, CREAM, a, anchor="rm")
            c.text((C[0], C[1] + 120 + dy), names[2], 60, CREAM, a)
            c.text((736, 556 + dy), verb, 54, ORANGE, a, "medium", "lm")
            c.text((748, 1096 + dy), verb, 54, TEAL, a, "medium", "lm")
