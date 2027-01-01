# Animation

`animate render episodes/ep01` draws every frame with Pillow at 2160x3840, shrinks it to 1080x1920,
encodes one file per beat in `build/scenes/`, joins them and adds `build/narration.wav`. It needs
`build/timing.json` first (`narration build`, or `narration time --track` for a finished track).

- `style.py`: palette, fonts, sizes, caption position and easing. Change it here and every episode follows.
- `draw.py`: `Canvas` with lines and arrows, stations, the train, pills, text and Computer Modern math.
- `captions.py`: always-on captions, cream with the spoken word in gold.
- `render.py`: beat files, joining, sound.

## Writing an episode

`episodes/epNN/scenes.py` defines `draw(canvas, t, timing)`, which paints the frame at time `t` in
seconds. Take times from the voice rather than typing numbers, so a re-recorded line stays in sync:

```python
timing.mark("connect")                # a {connect} mark in script.yaml
timing.word("b5", "start")["start"]   # when a word begins
timing.beat("b6")["start"]
```

A plain `animate render` redoes every beat when any code or timing changed. `--beats` redoes only the
ones you name, which is right after an edit that affects just those beats.

Inter Display is bundled under the SIL Open Font License (`fonts/LICENSE-Inter.txt`). Computer Modern
comes from matplotlib.
