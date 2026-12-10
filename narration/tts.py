"""Generate per-beat voiceover with a voice-cloning TTS engine (default Qwen3-TTS, Apache 2.0;
F5-TTS also supported but its weights are non-commercial).

Writes episodes/<ep>/audio/<beat>.wav plus audio/tts.json (text, seed, quality score per beat).
Each take is checked by transcribing it back; takes that skip or repeat words are retried.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from . import audio as A
from .lexicon import Lexicon
from .script import Script, load_script, project_root

GOOD = 0.9  # takes scoring below this are retried


def find_voice(root: Path, name: str) -> tuple[Path, str]:
    vdir = root / "voices" / name
    if not vdir.is_dir():
        raise FileNotFoundError(
            f"voice '{name}' not found: put a 5-15 s clip at {vdir}/ref.wav and its exact words in {vdir}/ref.txt")
    refs = sorted(p for p in vdir.iterdir() if p.stem == "ref" and p.suffix.lower() in A.AUDIO_EXTS)
    if not refs:
        raise FileNotFoundError(f"no ref audio (ref.wav/.mp3/...) in {vdir}")
    txt = vdir / "ref.txt"
    return refs[0], (txt.read_text(encoding="utf-8").strip() if txt.exists() else "")


def tts_text(script: Script, lex: Lexicon) -> dict[str, str]:
    return {b.id: (b.say.strip() if b.say else lex.apply(b.spoken)) for b in script.beats}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _seed_all(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _Qwen3:
    DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

    def __init__(self, model: str | None, device: str | None):
        import torch
        from qwen_tts import Qwen3TTSModel  # heavy import; only when generating
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif device == "cuda":
            device = "cuda:0"
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        kwargs = {"device_map": device, "dtype": dtype}
        try:
            import flash_attn  # noqa: F401  optional; lowers VRAM use
            if device.startswith("cuda"):
                kwargs["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
        self.name = model or self.DEFAULT_MODEL
        self.tts = Qwen3TTSModel.from_pretrained(self.name, **kwargs)
        self._prompts: dict = {}

    def say(self, ref: Path, ref_text: str, text: str, seed: int, s) -> tuple:
        if not ref_text:
            raise ValueError(f"Qwen3-TTS needs the exact words of the reference clip in {ref.parent / 'ref.txt'}")
        key = (str(ref), ref_text)
        if key not in self._prompts:  # build the voice prompt once per voice
            self._prompts[key] = self.tts.create_voice_clone_prompt(ref_audio=str(ref), ref_text=ref_text)
        _seed_all(seed)
        extra = {"temperature": s.temperature} if s.temperature is not None else {}
        wavs, sr = self.tts.generate_voice_clone(text=text, language=s.language,
                                                 voice_clone_prompt=self._prompts[key], **extra)
        return np.asarray(wavs[0], dtype=np.float32), sr


class _F5:
    DEFAULT_MODEL = "F5TTS_v1_Base"

    def __init__(self, model: str | None, device: str | None):
        from f5_tts.api import F5TTS  # heavy import (torch); only when generating
        self.name = model or self.DEFAULT_MODEL
        self.tts = F5TTS(model=self.name, device=device)

    def say(self, ref: Path, ref_text: str, text: str, seed: int, s) -> tuple:
        wav, sr, _ = self.tts.infer(ref_file=str(ref), ref_text=ref_text, gen_text=text, seed=seed,
                                    speed=s.speed, nfe_step=s.nfe_step, cfg_strength=s.cfg_strength,
                                    show_info=lambda *a, **k: None)
        return wav, sr


ENGINES = {"qwen3": _Qwen3, "f5": _F5}


def generate(episode_dir: str | Path, *, only: list[str] | None = None, force: bool = False, takes: int = 1,
             retries: int = 2, check: bool = True, device: str | None = None,
             whisper_model: str | None = None, log=print) -> dict:
    ep = Path(episode_dir)
    script = load_script(ep)
    root = project_root(ep)
    lex = Lexicon.load(root / "lexicon.yaml")
    ref, ref_text = find_voice(root, script.tts.voice)
    texts = tts_text(script, lex)
    audio_dir = ep / "audio"
    takes_dir = audio_dir / "takes"
    audio_dir.mkdir(exist_ok=True)
    manifest_path = audio_dir / "tts.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    s = script.tts
    if s.engine not in ENGINES:
        raise ValueError(f"unknown tts engine '{s.engine}' (choose from {', '.join(ENGINES)})")
    settings = {"engine": s.engine, "model": s.model, "language": s.language, "temperature": s.temperature,
                "voice": s.voice, "ref": _sha(ref), "ref_text": ref_text}
    if s.engine == "f5":
        settings.update(speed=s.speed, nfe_step=s.nfe_step, cfg_strength=s.cfg_strength)
    engine = None
    if only:
        unknown = set(only) - {b.id for b in script.beats}
        if unknown:
            raise ValueError(f"unknown beats: {', '.join(sorted(unknown))}")

    for beat in script.beats:
        if only and beat.id not in only:
            continue
        text = texts[beat.id]
        key = hashlib.sha256(json.dumps([text, settings], sort_keys=True).encode()).hexdigest()[:16]
        out = audio_dir / f"{beat.id}.wav"
        prev = manifest.get(beat.id, {})
        if out.exists() and prev.get("key") == key and not force and not only:
            log(f"  {beat.id}: unchanged, keeping (score {prev.get('score', '?')})")
            continue
        if engine is None:
            log(f"loading {s.engine} ({s.model or ENGINES[s.engine].DEFAULT_MODEL}); voice '{s.voice}'")
            engine = ENGINES[s.engine](s.model, device)
        best = None
        n_total = takes + (retries if check else 0)
        for k in range(n_total):
            if k >= takes and best and best["score"] >= GOOD:
                break
            seed = s.seed + k if (s.seed is not None) else random.randint(0, 2**31 - 1)
            wav, sr = engine.say(ref, ref_text, text, seed, s)
            takes_dir.mkdir(exist_ok=True)
            take = takes_dir / f"{beat.id}_take{k + 1}_seed{seed}.wav"
            A.write_wav(take, wav, sr)
            score = _score(take, beat, text, whisper_model) if check else None
            log(f"  {beat.id} take {k + 1}: seed {seed}" + (f", score {score:.2f}" if score is not None else ""))
            if best is None or (score is not None and score > best["score"]):
                best = {"path": take, "seed": seed, "score": score if score is not None else 1.0}
        out.write_bytes(best["path"].read_bytes())
        manifest[beat.id] = {"key": key, "engine": s.engine, "text": text, "seed": best["seed"], "take": best["path"].name,
                             "score": round(best["score"], 3) if check else None}
        if check and best["score"] < GOOD:
            log(f"  {beat.id}: best take still scores {best['score']:.2f}; listen to audio/takes/ "
                f"or rephrase with a `say:` line")
        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest


def _score(path: Path, beat, text: str, whisper_model: str | None) -> float:
    from .align import DEFAULT_MODEL, match_ratio, transcribe
    asr = transcribe(path, prompt=beat.spoken, model=whisper_model or DEFAULT_MODEL)
    words, _ = beat.tokens()
    return max(match_ratio(words, asr), match_ratio(text.split(), asr))
