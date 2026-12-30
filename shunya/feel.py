"""
ShunyaFeel v1 — 1.8 MB Multilingual Voice Emotion & Prosody Detector (Apache 2.0)

Zero PyTorch required at inference — runs on pure NumPy + ONNX Runtime CPU:
  - 1.64 ms per 3.0s utterance (~1,830x real-time on 1 CPU thread)
  - Detects 6 voice emotions: neutral, happy, sad, angry, fearful, disgust
  - Trained on English (CREMA-D) + Hindi & Marathi (AI4Bharat Rasa)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort

DEFAULT_HF_REPO = "ShUnYA200/ShunyaFeel-v1"
MODEL_REL_PATH = "export/shunya_feel_v1.onnx"

EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "disgust"]
SR = 16000
N_FFT = 512
HOP = 160
N_MELS = 64


def _build_mel_fb(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 60.0, fmax: float = 7600.0) -> np.ndarray:
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(1, c - l)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(1, r - c)
    return fb


def _hann_window(n: int = N_FFT) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float32) / n)).astype(np.float32)


def _resolve_model(model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO) -> Path:
    if model_path:
        p = Path(model_path)
        if p.is_dir():
            for rel in (MODEL_REL_PATH, "shunya_feel_v1.onnx"):
                if (p / rel).exists():
                    return p / rel
        if p.exists():
            return p
        raise FileNotFoundError(f"Model not found at: {model_path}")

    local_default = Path(__file__).resolve().parent / MODEL_REL_PATH
    if local_default.exists():
        return local_default

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=MODEL_REL_PATH))


def load_audio_16k(path: str) -> np.ndarray:
    p = str(path)
    if p.lower().endswith(".wav"):
        try:
            with wave.open(p, "rb") as wf:
                ch, sr, sw = wf.getnchannels(), wf.getframerate(), wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    wav = wav.reshape(-1, ch).mean(axis=1)
                if sr == SR:
                    return wav
        except Exception:
            pass
    try:
        import soundfile as sf

        wav, sr = sf.read(p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            n_out = max(1, int(round(len(wav) * SR / sr)))
            wav = np.interp(
                np.linspace(0.0, len(wav) - 1, n_out, dtype=np.float32),
                np.arange(len(wav), dtype=np.float32),
                wav,
            ).astype(np.float32)
        return wav.astype(np.float32)
    except Exception:
        pass

    cmd = ["ffmpeg", "-y", "-i", p, "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


class ShunyaFeel:
    """1.8 MB EN / HI / MR voice emotion & prosody classifier."""

    def __init__(self, model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO, num_threads: int = 1):
        self.model_path = _resolve_model(model_path=model_path, repo_id=repo_id)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.mel_fb = _build_mel_fb()
        self.win = _hann_window(N_FFT)

    def _extract_mel(self, wav: np.ndarray) -> np.ndarray:
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if len(wav) < N_FFT + HOP * 4:
            wav = np.pad(wav, (0, N_FFT + HOP * 4 - len(wav)))
        n_frames = (len(wav) - N_FFT) // HOP + 1
        stride = wav.strides[0]
        frames = np.lib.stride_tricks.as_strided(wav, shape=(n_frames, N_FFT), strides=(HOP * stride, stride))
        spec = np.fft.rfft(frames * self.win, n=N_FFT, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = (np.log(np.maximum(self.mel_fb @ power.T, 1e-7)) + 5.0) / 5.0
        return mel[None, :, :].astype(np.float32)

    def predict_array(self, wav: np.ndarray, sr: int = SR) -> Dict:
        """Predict emotion from a mono float32 waveform."""
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if sr != SR:
            n_out = max(1, int(round(len(wav) * SR / sr)))
            wav = np.interp(
                np.linspace(0.0, len(wav) - 1, n_out, dtype=np.float32),
                np.arange(len(wav), dtype=np.float32),
                wav,
            ).astype(np.float32)
        t0 = time.perf_counter()
        mel = self._extract_mel(wav)
        logits = self.sess.run(None, {"mel": mel})[0][0]
        logits = logits - np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        idx = int(np.argmax(probs))
        return {
            "emotion": EMOTIONS[idx],
            "confidence": round(float(probs[idx]), 4),
            "scores": {e: round(float(p), 4) for e, p in zip(EMOTIONS, probs)},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def predict_file(self, audio_path: str) -> Dict:
        return self.predict_array(load_audio_16k(audio_path), sr=SR)


def main():
    ap = argparse.ArgumentParser(description="ShunyaFeel v1 — 1.8 MB Voice Emotion Detector")
    ap.add_argument("audio", help="Path to audio file")
    ap.add_argument("--model", default=None, help="Optional local path to shunya_feel_v1.onnx")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    args = ap.parse_args()

    feel = ShunyaFeel(model_path=args.model)
    res = feel.predict_file(args.audio)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Emotion: {res['emotion']} ({res['confidence']*100:.1f}%) | {res['elapsed_ms']:.2f} ms")
        ranked = sorted(res["scores"].items(), key=lambda x: -x[1])
        print("  " + "  ".join(f"{k}:{v*100:.0f}%" for k, v in ranked))


if __name__ == "__main__":
    main()
