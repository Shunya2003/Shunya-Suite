"""
ShunyaHD v1 — 5.1 MB Audio Super-Resolution / Bandwidth Extension (Apache 2.0)

Zero PyTorch required at inference — runs on NumPy + SciPy + ONNX Runtime CPU:
  - 32.5x real-time on MacBook Air M4 CPU (10s audio upscaled to 24 kHz in ~308 ms)
  - Restores crisp 4–12 kHz high frequencies from muffled 4 / 8 / 12 kHz phone or laptop audio
"""

from __future__ import annotations

import argparse
import math
import subprocess
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import scipy.signal as sig

DEFAULT_HF_REPO = "ShUnYA200/ShunyaHD-v1"
MODEL_REL_PATH = "export/shunya_hd_v1.onnx"

SR = 24000
N_FFT = 1024
HOP = 256
COMP = 0.3


def _resolve_model(model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO) -> Path:
    if model_path:
        p = Path(model_path)
        if p.is_dir():
            for rel in (MODEL_REL_PATH, "shunya_hd_v1.onnx"):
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


def _resample_to_24k(wav: np.ndarray, sr: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sr == SR:
        return wav
    g = math.gcd(SR, int(sr))
    return sig.resample_poly(wav, SR // g, int(sr) // g).astype(np.float32)


def load_audio_24k(path: str) -> np.ndarray:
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
                return _resample_to_24k(wav, sr)
        except Exception:
            pass
    try:
        import soundfile as sf

        wav, sr = sf.read(p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return _resample_to_24k(wav, sr)
    except Exception:
        pass

    cmd = ["ffmpeg", "-y", "-i", p, "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def save_wav_24k(path: str, wav: np.ndarray):
    wav_i16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(wav_i16.tobytes())


class ShunyaHD:
    """5.1 MB 24 kHz neural audio super-resolution (bandwidth extension)."""

    def __init__(self, model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO, num_threads: int = 0):
        self.model_path = _resolve_model(model_path=model_path, repo_id=repo_id)
        opts = ort.SessionOptions()
        if num_threads > 0:
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
        self._win_sum = float(self.win.sum())
        self.sample_rate = SR

    def _upscale_chunk(self, wav_24k: np.ndarray) -> np.ndarray:
        n_orig = len(wav_24k)
        if n_orig < N_FFT:
            wav_24k = np.pad(wav_24k, (0, N_FFT - n_orig))
        _, _, Z = sig.stft(
            wav_24k, fs=SR, window=self.win, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="even", padded=True
        )
        Z = Z * self._win_sum
        mag = np.maximum(np.abs(Z), 1e-7)
        scale = mag ** (COMP - 1.0)
        x_ri = np.stack([Z.real * scale, Z.imag * scale], axis=0)[None, :, :, :].astype(np.float32)
        y_ri = self.sess.run(None, {"spec_ri": x_ri})[0][0]
        r, im = y_ri[0], y_ri[1]
        mag_c = np.sqrt(r * r + im * im + 1e-12)
        inv_s = mag_c ** ((1.0 / COMP) - 1.0)
        Z_enh = (r * inv_s + 1j * im * inv_s) / self._win_sum
        _, out = sig.istft(
            Z_enh, fs=SR, window=self.win, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=True
        )
        return out[:n_orig].astype(np.float32)

    def upscale(self, wav: np.ndarray, sr: int = SR, chunk_sec: float = 10.0, overlap_sec: float = 0.4) -> np.ndarray:
        """Upscale any mono audio waveform to crisp 24 kHz studio bandwidth."""
        wav_24k = _resample_to_24k(wav, sr)
        chunk_len = int(chunk_sec * SR)
        if len(wav_24k) <= chunk_len:
            return self._upscale_chunk(wav_24k)

        ov = int(overlap_sec * SR)
        step = max(SR, chunk_len - ov)
        out = np.zeros_like(wav_24k)
        weight = np.zeros_like(wav_24k)
        fade = np.linspace(0.0, 1.0, ov, dtype=np.float32)

        for start in range(0, len(wav_24k), step):
            end = min(len(wav_24k), start + chunk_len)
            seg = self._upscale_chunk(wav_24k[start:end])
            w = np.ones(len(seg), dtype=np.float32)
            if start > 0 and len(seg) >= ov:
                w[:ov] = fade
            if end < len(wav_24k) and len(seg) >= ov:
                w[-ov:] = fade[::-1]
            out[start:end] += seg * w
            weight[start:end] += w

        return (out / np.maximum(weight, 1e-6)).astype(np.float32)

    def upscale_file(self, in_path: str, out_path: str) -> dict:
        wav_24k = load_audio_24k(in_path)
        t0 = time.perf_counter()
        hd = self.upscale(wav_24k, sr=SR)
        elapsed = time.perf_counter() - t0
        save_wav_24k(out_path, hd)
        dur = len(wav_24k) / SR
        return {"duration": dur, "elapsed": elapsed, "rtf": elapsed / max(dur, 1e-6), "out_path": out_path}


def main():
    ap = argparse.ArgumentParser(description="ShunyaHD v1 — 5.1 MB 24 kHz Audio Super-Resolution")
    ap.add_argument("input", help="Path to low-bandwidth / phone-call audio file")
    ap.add_argument("output", nargs="?", default=None, help="Output 24 kHz WAV path (default: <input>_hd.wav)")
    ap.add_argument("--model", default=None, help="Optional local path to shunya_hd_v1.onnx")
    args = ap.parse_args()

    out_path = args.output or str(Path(args.input).with_suffix("")) + "_hd.wav"
    hd = ShunyaHD(model_path=args.model)
    res = hd.upscale_file(args.input, out_path)
    print(
        f"Upscaled {res['duration']:.2f}s to 24 kHz in {res['elapsed']*1000:.1f} ms "
        f"({1.0/max(res['rtf'], 1e-6):.1f}x real-time) -> {res['out_path']}"
    )


if __name__ == "__main__":
    main()
