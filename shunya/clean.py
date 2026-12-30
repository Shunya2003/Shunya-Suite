"""
ShunyaClean v1 — 5.6 MB Real-Time Neural Speech Denoiser & Dereverberation (Apache 2.0)

Zero PyTorch required at inference — runs on NumPy + SciPy + ONNX Runtime CPU:
  - 145x real-time on MacBook Air M4 CPU (10s audio in ~69 ms)
  - Removes fans, AC hum, street traffic, rain, keyboards, clicks, and room echo
  - Trained on English, Hindi, and Marathi speech + ESC-50 environmental noise
"""

from __future__ import annotations

import argparse
import subprocess
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import scipy.signal as sig

DEFAULT_HF_REPO = "ShUnYA200/ShunyaClean-v1"
MODEL_REL_PATH = "export/shunya_clean_v1.onnx"

SR = 16000
N_FFT = 512
HOP = 256
COMP = 0.3


def _resolve_model(model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO) -> Path:
    if model_path:
        p = Path(model_path)
        if p.is_dir():
            for rel in (MODEL_REL_PATH, "shunya_clean_v1.onnx"):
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
    """Load audio file as 16 kHz mono float32."""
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


def save_wav_16k(path: str, wav: np.ndarray):
    wav_i16 = np.clip(wav, -1.0, 1.0)
    wav_i16 = (wav_i16 * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(wav_i16.tobytes())


class ShunyaClean:
    """Real-time CPU neural speech denoiser and dereverberator."""

    def __init__(self, model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO, num_threads: int = 0):
        self.model_path = _resolve_model(model_path=model_path, repo_id=repo_id)
        opts = ort.SessionOptions()
        if num_threads > 0:
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
        self._win_sum = float(self.win.sum())

    def _denoise_chunk(self, wav: np.ndarray) -> np.ndarray:
        n_orig = len(wav)
        if n_orig < N_FFT:
            wav = np.pad(wav, (0, N_FFT - n_orig))
        _, _, Z = sig.stft(
            wav, fs=SR, window=self.win, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="even", padded=True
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

    def enhance(self, wav: np.ndarray, chunk_sec: float = 15.0, overlap_sec: float = 0.5) -> np.ndarray:
        """Denoise a 16 kHz mono float32 waveform (automatically chunks long recordings)."""
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        chunk_len = int(chunk_sec * SR)
        if len(wav) <= chunk_len:
            return self._denoise_chunk(wav)

        ov = int(overlap_sec * SR)
        step = max(SR, chunk_len - ov)
        out = np.zeros_like(wav)
        weight = np.zeros_like(wav)
        fade = np.linspace(0.0, 1.0, ov, dtype=np.float32)

        for start in range(0, len(wav), step):
            end = min(len(wav), start + chunk_len)
            seg = self._denoise_chunk(wav[start:end])
            w = np.ones(len(seg), dtype=np.float32)
            if start > 0 and len(seg) >= ov:
                w[:ov] = fade
            if end < len(wav) and len(seg) >= ov:
                w[-ov:] = fade[::-1]
            out[start:end] += seg * w
            weight[start:end] += w

        return (out / np.maximum(weight, 1e-6)).astype(np.float32)

    def enhance_file(self, in_path: str, out_path: str) -> dict:
        wav = load_audio_16k(in_path)
        t0 = time.perf_counter()
        clean = self.enhance(wav)
        elapsed = time.perf_counter() - t0
        save_wav_16k(out_path, clean)
        dur = len(wav) / SR
        return {"duration": dur, "elapsed": elapsed, "rtf": elapsed / max(dur, 1e-6), "out_path": out_path}


def main():
    ap = argparse.ArgumentParser(description="ShunyaClean v1 — 5.6 MB CPU Speech Denoiser & Dereverb")
    ap.add_argument("input", help="Path to noisy audio file")
    ap.add_argument("output", nargs="?", default=None, help="Output WAV path (default: <input>_clean.wav)")
    ap.add_argument("--model", default=None, help="Optional local path to shunya_clean_v1.onnx")
    args = ap.parse_args()

    out_path = args.output or str(Path(args.input).with_suffix("")) + "_clean.wav"
    cleaner = ShunyaClean(model_path=args.model)
    res = cleaner.enhance_file(args.input, out_path)
    print(
        f"Cleaned {res['duration']:.2f}s in {res['elapsed']*1000:.1f} ms "
        f"({1.0/max(res['rtf'], 1e-6):.1f}x real-time) -> {res['out_path']}"
    )


if __name__ == "__main__":
    main()
