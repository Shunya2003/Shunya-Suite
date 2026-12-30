"""ShunyaTTS wrapper around ShUnYA200/ShunyaVoice-v1 (EN / HI / MR offline CPU TTS)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Optional


DEFAULT_HF_REPO = "ShUnYA200/ShunyaVoice-v1"


class ShunyaTTS:
    """Offline English, Hindi, and Marathi Text-to-Speech (ShunyaVoice v1)."""

    def __init__(self, model_dir: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO, device: str = "cpu"):
        if model_dir is None:
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download(repo_id=repo_id)
        self.model_dir = Path(model_dir)
        code_dir = self.model_dir / "code"
        if code_dir.is_dir() and str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))

        spec = importlib.util.spec_from_file_location("_shunya_voice_mod", str(self.model_dir / "shunya.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._engine = mod.Shunya(folder=str(self.model_dir), device=device, hf_repo=repo_id)
        self.sample_rate = getattr(mod, "SR", 24000)

    def say(self, text: str, lang: str = "hi", voice: str = "female", bright: float = 1.0, fast: bool = False):
        """Synthesize speech waveform (24 kHz float32 numpy array)."""
        return self._engine.say(text, lang=lang, voice=voice, bright=bright, fast=fast)

    def save(self, text: str, out_path: str, lang: str = "hi", voice: str = "female", bright: float = 1.0, fast: bool = False):
        """Synthesize speech and write directly to a 24 kHz WAV file."""
        import numpy as np
        import wave

        wav = self.say(text, lang=lang, voice=voice, bright=bright, fast=fast)
        wav_i16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(wav_i16.tobytes())
        return out_path
