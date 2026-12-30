"""
ShunyaEar v1 — 3.7 MB Real-Time 50-Class Sound Event Tagger (Apache 2.0)

Zero PyTorch required at inference — runs on pure NumPy + ONNX Runtime CPU:
  - 3.97 ms per 5.0s clip (~1,260x real-time on 1 CPU thread)
  - Classifies 50 real-world acoustic events (siren, clapping, crying_baby, coughing,
    laughing, rain, thunder, keyboard_typing, glass_breaking, door_wood_knock, etc.)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

DEFAULT_HF_REPO = "ShUnYA200/ShunyaEar-v1"
MODEL_REL_PATH = "export/shunya_ear_v1.onnx"
LABELS_REL_PATH = "export/labels.json"

SR = 16000
WIN_SAMPLES = 80000  # 5.0s
N_FFT = 512
HOP = 160
N_MELS = 64


def _build_mel_fb(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 40.0, fmax: float = 7800.0) -> np.ndarray:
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


def _resolve_assets(model_dir: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO) -> Tuple[Path, Path]:
    if model_dir:
        d = Path(model_dir)
        if d.is_file():
            return d, d.parent / "labels.json"
        for sub in (d / "export", d):
            m, l = sub / "shunya_ear_v1.onnx", sub / "labels.json"
            if m.exists() and l.exists():
                return m, l
        raise FileNotFoundError(f"shunya_ear_v1.onnx / labels.json not found in {model_dir}")

    local_exp = Path(__file__).resolve().parent / "export"
    if (local_exp / "shunya_ear_v1.onnx").exists() and (local_exp / "labels.json").exists():
        return local_exp / "shunya_ear_v1.onnx", local_exp / "labels.json"

    from huggingface_hub import hf_hub_download

    m = Path(hf_hub_download(repo_id=repo_id, filename=MODEL_REL_PATH))
    l = Path(hf_hub_download(repo_id=repo_id, filename=LABELS_REL_PATH))
    return m, l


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


class ShunyaEar:
    """3.7 MB 50-class environmental & acoustic sound event tagger."""

    def __init__(self, model_dir: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO, num_threads: int = 1):
        self.model_path, self.labels_path = _resolve_assets(model_dir=model_dir, repo_id=repo_id)
        with open(self.labels_path, encoding="utf-8") as f:
            self.labels: List[str] = json.load(f)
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
        peak = np.abs(wav).max()
        if peak > 1e-6:
            wav = wav / peak
        n_frames = (len(wav) - N_FFT) // HOP + 1
        stride = wav.strides[0]
        frames = np.lib.stride_tricks.as_strided(wav, shape=(n_frames, N_FFT), strides=(HOP * stride, stride))
        spec = np.fft.rfft(frames * self.win, n=N_FFT, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = np.log(np.maximum(self.mel_fb @ power.T, 1e-7)).astype(np.float32)
        mel = (mel - mel.mean()) / (mel.std() + 1e-5)
        return mel[None, None, :, :]

    def tag_array(self, wav: np.ndarray, sr: int = SR, top_k: int = 5) -> Dict:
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
        order = np.argsort(-probs)[:top_k]
        top = [{"label": self.labels[int(i)], "score": round(float(probs[int(i)]), 4)} for i in order]
        return {
            "top_event": top[0]["label"],
            "confidence": top[0]["score"],
            "top_k": top,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def tag_file(self, audio_path: str, top_k: int = 5) -> Dict:
        return self.tag_array(load_audio_16k(audio_path), sr=SR, top_k=top_k)


def main():
    ap = argparse.ArgumentParser(description="ShunyaEar v1 — 3.7 MB 50-Class Sound Event Tagger")
    ap.add_argument("audio", help="Path to audio file")
    ap.add_argument("--model-dir", default=None, help="Optional local folder with shunya_ear_v1.onnx + labels.json")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    ear = ShunyaEar(model_dir=args.model_dir)
    res = ear.tag_file(args.audio, top_k=args.top_k)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Top event: {res['top_event']} ({res['confidence']*100:.1f}%) | {res['elapsed_ms']:.2f} ms")
        for item in res["top_k"]:
            print(f"  {item['label']:<20s} {item['score']*100:5.1f}%")


if __name__ == "__main__":
    main()
