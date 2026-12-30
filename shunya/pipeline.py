"""ShunyaPipeline — Chains ShunyaClean -> ShunyaVAD -> ShunyaSTT on CPU."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .clean import ShunyaClean, load_audio_16k
from .stt import ShunyaSTT
from .vad import ShunyaVAD


class ShunyaPipeline:
    """All-in-one noisy-audio transcription pipeline (Clean -> VAD -> STT)."""

    def __init__(
        self,
        use_clean: bool = True,
        use_vad: bool = True,
        clean_model: Optional[str] = None,
        vad_model: Optional[str] = None,
        stt_dir: Optional[str] = None,
    ):
        self.cleaner = ShunyaClean(model_path=clean_model) if use_clean else None
        self.vad = ShunyaVAD(model_path=vad_model) if use_vad else None
        self.stt = ShunyaSTT(model_dir=stt_dir)

    def transcribe_file(
        self,
        audio_path: str,
        lang: str = "auto",
        fast: bool = False,
        punctuate: bool = True,
    ) -> Dict:
        wav = load_audio_16k(audio_path)
        return self.transcribe_array(wav, sr=16000, lang=lang, fast=fast, punctuate=punctuate)

    def transcribe_array(
        self,
        wav: np.ndarray,
        sr: int = 16000,
        lang: str = "auto",
        fast: bool = False,
        punctuate: bool = True,
    ) -> Dict:
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if sr != 16000:
            n_out = max(1, int(round(len(wav) * 16000 / sr)))
            wav = np.interp(
                np.linspace(0.0, len(wav) - 1, n_out, dtype=np.float32),
                np.arange(len(wav), dtype=np.float32),
                wav,
            ).astype(np.float32)

        if self.cleaner is not None:
            wav = self.cleaner.enhance(wav)
        if self.vad is not None:
            wav = self.vad.trim_silence(wav)

        # Already cleaned & trimmed by ShunyaClean + ShunyaVAD
        res = self.stt.transcribe_array(
            wav,
            sr=16000,
            lang=lang,
            beam_width=1 if fast else 32,
            trim=False,
            denoise=False,
        )
        if not punctuate and "raw_text" in res:
            res["text"] = res["raw_text"]
        return res
