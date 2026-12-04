# catvideos

Short vertical explainer videos about category theory. Each episode is a script of timed beats;
the narration pipeline turns it into a voiceover with word timings, and Python (Pillow + ffmpeg)
animates the scenes in sync with it.

## Layout

```
narration/        voiceover pipeline: script beats -> F5-TTS -> loudnorm -> word alignment
animate/          frame rendering synced to build/timing.json (coming)
episodes/epNN/    script.yaml per episode; audio/ and build/ are generated and not committed
voices/default/   put ref.wav + ref.txt here locally (ignored by git)
lexicon.yaml      pronunciation fixes shared by every episode
tests/
```

## Setup (on the machine with the GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[tts,dev]"
```
ffmpeg must be on your PATH.

## Making an episode

```bash
narration tts episodes/ep01 --then-build   # voiceover + build/timing.json + build/captions.srt
```
Full pipeline docs live in `narration/README.md`.

## Notes
- The F5-TTS pretrained model is CC-BY-NC (non-commercial). Fine for unmonetized posts; check
  before monetizing.
- Your voice reference clip and all generated audio/video stay out of git (see `.gitignore`).
