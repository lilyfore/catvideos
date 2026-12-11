# Narration pipeline

Turns an episode script (timed beats) into a finished voiceover track plus the timing data the
animation syncs to.

```
episodes/ep01/script.yaml ──tts (Qwen3-TTS)──▶ audio/b1.wav … ──build──▶ build/narration.wav
                          (or your own recordings in audio/)          build/timing.json
                                                                       build/captions.srt
```

## Setup (on the machine with the GPU)

Windows + conda (e.g. your `vidgen` env, which already has PyTorch with CUDA):
```bash
conda activate vidgen
winget install Gyan.FFmpeg                   # or: conda install -c conda-forge ffmpeg
pip install -e ".[tts,dev]"                  # Qwen3-TTS + faster-whisper
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # should print True
```
If that prints `False`, reinstall torch and torchaudio for your CUDA version from
https://pytorch.org/get-started/locally/.
The first run downloads the Qwen3-TTS model (~4 GB for 1.7B) and the whisper model used for
checking (`small.en`, ~0.5 GB). With less than ~8 GB of VRAM, use the 0.6B model (see below).
`flash-attn` is optional (it lowers VRAM) and hard to install on Windows; the pipeline uses it only
if it is already installed.

## Your voice

Put a clean 5–15 second clip of the voice at `voices/default/ref.wav` and its exact words in
`voices/default/ref.txt` (required). The model copies the voice, pace and mood of this clip, so
record it in the tone you want for the series (calm, clear, no music, little room echo). Use another
folder name and set `tts: {voice: name}` in a script to switch voices. Clone only a voice you have
the right to use (your own is simplest).

## Making an episode

```bash
narration script episodes/ep01            # beats, estimated length, and what the voice will actually say
narration build episodes/ep01 --placeholder   # timing from the text alone, to start animating early
narration tts episodes/ep01 --then-build      # generate every beat, then build
narration tts episodes/ep01 --beats b5        # re-roll one line you didn't like (new random seed)
narration tts episodes/ep01 --takes 3         # 3 takes per beat, keeps the best; all kept in audio/takes/
narration build episodes/ep01             # rebuild after changing clips (also works with your own recordings)
```
(`python -m narration …` works too.)

`tts` only regenerates beats whose text or settings changed. Every take is transcribed back and
scored; a take that skips or repeats words (score under 0.9) is retried up to twice. You can listen
to every take in `audio/takes/` and copy the one you like over `audio/<beat>.wav`, then `build`.

### Own recordings instead
Drop files in `episodes/<ep>/audio/` named by beat (`b3.wav`, `beat03.mp3`, `03.m4a`; a later
`b3_take2.wav` wins), or a single file of the whole script with a clear pause (~1 s) between beats,
which is split automatically. Then run `build`.

## The script

```yaml
episode: 1
title: Math from a bird's-eye view
padding: {lead_in: 0.3, between_beats: 0.35, tail: 0.8}   # seconds of silence
tts:
  engine: qwen3            # qwen3 (default, Apache 2.0) or f5 (non-commercial weights)
  model: null              # null = Qwen/Qwen3-TTS-12Hz-1.7B-Base; or Qwen/Qwen3-TTS-12Hz-0.6B-Base
  voice: default
  language: English
  temperature: null        # lower (e.g. 0.6) = steadier delivery; null = model default
  seed: null               # fixed number = repeatable takes
beats:
  - id: b5
    narration: "Every arrow has a start and an end. We write: {f}f, from A to B."
    on_screen: "Train rides from A to B; f : A → B appears below"
    say: "Every arrow has a start and an end. We write: eff, from ay to bee."   # optional
```

- `{name}` marks are not spoken; each gets the time the next word starts (`timing.mark("f")`).
- `lexicon.yaml` fixes pronunciation for every episode (single letters, `.pdf`, Yoneda…).
  Captions always keep the script's spelling. `say:` overrides one beat completely.

## build/timing.json

Times are seconds on `narration.wav`. Each beat has `start`/`end` (scene boundaries, cut halfway
through the pause between beats), `speech_start`/`speech_end`, `words` (text, start, end),
`marks`, and an `align` report. `captions` are short chunks (≤16 characters) with per-word times,
for the word-by-word gold highlight. In the animation code:

```python
from narration import load_timing
T = load_timing("episodes/ep01")            # reads build/timing.json
for frame in range(T.n_frames):
    t = frame / T.fps
    beat = T.beat_at(t)
    zoom = T.progress(t, T.mark("zoom"), T.mark("dot"))    # 0..1 between two spoken words
    cap, i = T.caption_at(t)                  # caption on screen, index of the word being spoken
```
Mux: `ffmpeg -i frames.mp4 -i build/narration.wav -c:v copy -c:a aac -shortest out.mp4`.

The track is loudness-normalized to −14 LUFS (TikTok/Shorts level), peaks under −1 dBTP.

## Notes
- Licensing: Qwen3-TTS code and weights are Apache 2.0, fine for monetized videos. F5-TTS
  (`engine: f5`, install with `pip install -e ".[f5]"`) has CC-BY-NC weights: non-commercial only.
- Qwen3-TTS has no speed setting; to change pace, re-record `ref.wav` at the pace you want.
- `--no-align` skips speech recognition and spreads words evenly over each clip.
- Tests: `pip install -e ".[dev]" && pytest`.
