# catvideos

Short vertical explainer videos about category theory (9:16, 60–90 s). Each episode is a script of
timed beats. The narration pipeline turns that script into a voiceover with word-level timings and
captions, and Python (Pillow + ffmpeg) animates the scenes in sync with it.

## Layout

```
narration/        voiceover pipeline: script beats -> Qwen3-TTS -> loudnorm -> word alignment
animate/          shared look (palette, stations, lines, train, captions) and the renderer
episodes/epNN/    script.yaml and scenes.py per episode; audio/ and build/ are generated and not committed
voices/default/   your ref.wav + ref.txt go here (kept out of git)
lexicon.yaml      pronunciation fixes shared by every episode
tests/
```

## Setup (Windows, conda, NVIDIA GPU)

```bash
conda activate vidgen
winget install Gyan.FFmpeg            # or: conda install -c conda-forge ffmpeg
pip install -e ".[tts,dev]"           # Qwen3-TTS + faster-whisper + pytest
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
PyTorch with CUDA should already be in the env. If the last line prints `False` or a `+cpu`
version, the install replaced it: reinstall torch and torchaudio from
https://pytorch.org/get-started/locally/ with the command for your CUDA version.

The first run downloads the Qwen3-TTS model (~4 GB) and a small whisper model (~0.5 GB) used to
check takes and time each word.

## Quick start: Video 1

1. Record 5–15 seconds of the narration voice, clean and in the tone you want for the series.
   Save it as `voices/default/ref.wav`, and its exact words in `voices/default/ref.txt`.
2. Generate the voiceover and timing:
   ```bash
   narration tts episodes/ep01 --then-build
   ```
3. Listen to `episodes/ep01/build/narration.wav`. To redo one line, run
   `narration tts episodes/ep01 --beats b5` and then `narration build episodes/ep01`.

Outputs in `episodes/ep01/build/`:
- `narration.wav`: the full voiceover, loudness-normalized for Shorts/TikTok (−14 LUFS).
- `timing.json`: when each beat, word and `{mark}` happens, plus the caption chunks. The animation reads this.
- `captions.srt`: plain subtitles.

## Make the video

```bash
animate render episodes/ep01               # build/ep01.mp4, synced to build/timing.json
animate render episodes/ep01 --beats b3,b6 # after an edit: redo those beats, reuse the rest
animate still episodes/ep01 21.9 30.6      # single frames, to check a change quickly
```
Details are in [animate/README.md](animate/README.md).

## Other commands

```bash
narration script episodes/ep01                 # beats, estimated length, what the voice will say
narration build episodes/ep01 --placeholder    # timing from the text alone, to animate before audio exists
narration time episodes/ep01 --track voice.wav # timing for one finished track (pip install -e ".[track]")
narration tts episodes/ep01 --takes 3          # 3 takes per beat; keeps the best, all saved in audio/takes/
pytest                                         # tests
```
You can also record each beat yourself: put `b1.wav`, `b2.wav`, … (or one file with ~1 s pauses
between beats) in `episodes/ep01/audio/` and run `narration build episodes/ep01`.

Script format, pronunciation fixes, voice settings (0.6B model for smaller GPUs, temperature,
seeds) and the `timing.json` layout are in [narration/README.md](narration/README.md).

## Notes
- Qwen3-TTS (the default voice engine) is Apache 2.0, code and weights, so monetized videos are
  fine. F5-TTS is still available as `tts: {engine: f5}` (`pip install -e ".[f5]"`), but its
  weights are non-commercial only.
- Clone only a voice you have the right to use.
- Your voice clip and all generated audio and video stay out of git (see `.gitignore`).
