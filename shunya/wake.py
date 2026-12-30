"""
ShunyaWake v1 — 0.17 MB Always-On "Hey Shunya" / "Shunya" Wake-Word Detector (Apache 2.0)

Zero PyTorch required at inference — runs on pure NumPy + ONNX Runtime CPU:
  - 0.46 ms per 1.5s window (~3,280x real-time, <0.5% of 1 CPU core at 10 Hz polling)
  - Detects "Hey Shunya", "Shunya", "हे शून्य", "शून्य" across EN / HI / MR
"""

from __future__ import annotations

import argparse
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort

DEFAULT_HF_REPO = "ShUnYA200/ShunyaWake-v1"
MODEL_REL_PATH = "export/shunya_wake_v1.onnx"

SR = 16000
WIN_SAMPLES = 24000  # 1.5s window
N_FFT = 512
HOP = 160            # 10 ms hop
N_MELS = 40


def _build_mel_fb(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 80.0, fmax: float = 7600.0) -> np.ndarray:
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
            for rel in (MODEL_REL_PATH, "shunya_wake_v1.onnx"):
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


class ShunyaWake:
    """0.17 MB always-on 'Hey Shunya' / 'Shunya' wake-word detector."""

    def __init__(self, model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO, num_threads: int = 1):
        self.model_path = _resolve_model(model_path=model_path, repo_id=repo_id)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.mel_fb = _build_mel_fb()
        self.win = _hann_window(N_FFT)

    def _extract_mel(self, wav_1500ms: np.ndarray) -> np.ndarray:
        wav = np.asarray(wav_1500ms, dtype=np.float32).reshape(-1)
        if len(wav) < WIN_SAMPLES:
            wav = np.pad(wav, (0, WIN_SAMPLES - len(wav)))
        else:
            wav = wav[:WIN_SAMPLES]
        n_frames = (len(wav) - N_FFT) // HOP + 1
        stride = wav.strides[0]
        frames = np.lib.stride_tricks.as_strided(wav, shape=(n_frames, N_FFT), strides=(HOP * stride, stride))
        spec = np.fft.rfft(frames * self.win, n=N_FFT, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = np.log(np.maximum(self.mel_fb @ power.T, 1e-7)).astype(np.float32)  # (40, T)
        mel = (mel - mel.mean(axis=-1, keepdims=True)) / (mel.std(axis=-1, keepdims=True) + 1e-5)
        return mel[None, None, :, :]

    def score_window(self, wav_1500ms: np.ndarray) -> float:
        """Return wake-word probability in [0, 1] for a 1.5s (24,000-sample) clip."""
        mel = self._extract_mel(wav_1500ms)
        logit = float(self.sess.run(None, {"mel": mel})[0][0])
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))

    def scan_audio(
        self,
        wav: np.ndarray,
        threshold: float = 0.75,
        step_ms: int = 160,
        cooldown_sec: float = 1.5,
    ) -> List[Dict[str, float]]:
        """Slide 1.5s window across an audio clip and return wake-word detections."""
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if len(wav) <= WIN_SAMPLES:
            p = self.score_window(wav)
            return [{"time": 0.0, "score": round(p, 4)}] if p >= threshold else []

        step = max(160, int(SR * step_ms / 1000))
        hits: List[Dict[str, float]] = []
        last_t = -1e9
        for st in range(0, len(wav) - WIN_SAMPLES + 1, step):
            p = self.score_window(wav[st : st + WIN_SAMPLES])
            t_sec = st / SR
            if p >= threshold and (t_sec - last_t) >= cooldown_sec:
                hits.append({"time": round(t_sec, 2), "score": round(p, 4)})
                last_t = t_sec
        return hits

    def create_stream(self, threshold: float = 0.75, cooldown_sec: float = 1.5) -> "WakeStream":
        """Create a stateful live-mic sliding-window detector."""
        return WakeStream(self, threshold=threshold, cooldown_sec=cooldown_sec)


class WakeStream:
    """Live microphone wake-word detector (feed any chunk size at 16 kHz)."""

    def __init__(self, wake: ShunyaWake, threshold: float = 0.75, cooldown_sec: float = 1.5):
        self.wake = wake
        self.threshold = threshold
        self.cooldown_sec = cooldown_sec
        self.reset()

    def reset(self):
        self.buf = np.zeros(WIN_SAMPLES, dtype=np.float32)
        self.samples_seen = 0
        self.last_hit_sample = -int(self.cooldown_sec * SR)

    def feed(self, chunk: np.ndarray) -> Dict[str, object]:
        """Push a new 16 kHz float32 chunk -> {'detected': bool, 'score': float}."""
        c = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = len(c)
        if n >= WIN_SAMPLES:
            self.buf[:] = c[-WIN_SAMPLES:]
        else:
            self.buf = np.roll(self.buf, -n)
            self.buf[-n:] = c
        self.samples_seen += n
        score = self.wake.score_window(self.buf)
        detected = False
        if score >= self.threshold and (self.samples_seen - self.last_hit_sample) >= int(self.cooldown_sec * SR):
            detected = True
            self.last_hit_sample = self.samples_seen
        return {"detected": detected, "score": score}


def main():
    ap = argparse.ArgumentParser(description="ShunyaWake v1 — 0.17 MB 'Hey Shunya' Wake-Word Detector")
    ap.add_argument("audio", help="Path to audio file")
    ap.add_argument("--model", default=None, help="Optional local path to shunya_wake_v1.onnx")
    ap.add_argument("--threshold", type=float, default=0.75, help="Detection threshold (default: 0.75)")
    args = ap.parse_args()

    wake = ShunyaWake(model_path=args.model)
    wav = load_audio_16k(args.audio)
    t0 = time.perf_counter()
    hits = wake.scan_audio(wav, threshold=args.threshold)
    elapsed = time.perf_counter() - t0
    print(f"Scanned {len(wav)/SR:.2f}s in {elapsed*1000:.1f} ms | Detections: {len(hits)}")
    for h in hits:
        print(f"  Wake detected at {h['time']:.2f}s (score={h['score']:.3f})")


if __name__ == "__main__":
    main()
