"""
ShunyaMatch v1 — 0.54 MB Offline Neural Audio Fingerprinter (Apache 2.0)

Zero PyTorch required at inference — runs on pure NumPy + ONNX Runtime CPU:
  - 0.38 ms per 1.0s fingerprint (~2,623x real-time on 1 CPU thread)
  - 64-dim L2-normalized contrastive audio fingerprint (robust to noise, reverb, +/-4% speed/pitch, quiet mics)
  - Built-in pure-NumPy AudioIndex for sub-millisecond Shazam-style audio matching
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import wave
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

DEFAULT_HF_REPO = "ShUnYA200/ShunyaMatch-v1"
MODEL_REL_PATH = "export/shunya_match_v1.onnx"

SR = 16000
SEG_LEN = 16000  # 1.0s window
N_FFT = 512
HOP = 160
N_MELS = 48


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
            for rel in (MODEL_REL_PATH, "shunya_match_v1.onnx"):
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


class ShunyaMatch:
    """0.54 MB neural audio fingerprinter (64-dim L2-normalized embeddings)."""

    def __init__(self, model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO, num_threads: int = 1):
        self.model_path = _resolve_model(model_path=model_path, repo_id=repo_id)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.mel_fb = _build_mel_fb()
        self.win = _hann_window(N_FFT)

    def _extract_mel_1s(self, wav_1s: np.ndarray) -> np.ndarray:
        wav = np.asarray(wav_1s, dtype=np.float32).reshape(-1)
        if len(wav) < SEG_LEN:
            wav = np.pad(wav, (0, SEG_LEN - len(wav)))
        else:
            wav = wav[:SEG_LEN]
        n_frames = (len(wav) - N_FFT) // HOP + 1
        stride = wav.strides[0]
        frames = np.lib.stride_tricks.as_strided(wav, shape=(n_frames, N_FFT), strides=(HOP * stride, stride))
        spec = np.fft.rfft(frames * self.win, n=N_FFT, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = np.log(np.maximum(self.mel_fb @ power.T, 1e-7)).astype(np.float32)
        mel = (mel - mel.mean()) / (mel.std() + 1e-5)
        return mel[None, None, :, :]

    def fingerprint_window(self, wav_1s: np.ndarray) -> np.ndarray:
        """Compute a 64-dim L2-normalized fingerprint for a 1.0s (16,000-sample) clip."""
        fp = self.sess.run(None, {"mel": self._extract_mel_1s(wav_1s)})[0][0]
        return (fp / (np.linalg.norm(fp) + 1e-8)).astype(np.float32)

    def fingerprint_audio(self, wav: np.ndarray, sr: int = SR, hop_sec: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """Compute overlapping 1.0s fingerprints -> (embeddings [N, 64], timestamps [N])."""
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if sr != SR:
            n_out = max(1, int(round(len(wav) * SR / sr)))
            wav = np.interp(
                np.linspace(0.0, len(wav) - 1, n_out, dtype=np.float32),
                np.arange(len(wav), dtype=np.float32),
                wav,
            ).astype(np.float32)
        if len(wav) <= SEG_LEN:
            return self.fingerprint_window(wav)[None, :], np.array([0.0], dtype=np.float32)

        step = max(1600, int(round(hop_sec * SR)))
        embs, times = [], []
        for st in range(0, len(wav) - SEG_LEN + 1, step):
            embs.append(self.fingerprint_window(wav[st : st + SEG_LEN]))
            times.append(st / SR)
        return np.stack(embs, axis=0), np.array(times, dtype=np.float32)

    def create_index(self) -> "AudioIndex":
        return AudioIndex(self)


class AudioIndex:
    """In-memory / .npz pure-NumPy audio fingerprint search index."""

    def __init__(self, matcher: ShunyaMatch):
        self.matcher = matcher
        self.embs: List[np.ndarray] = []
        self.track_ids: List[str] = []
        self.offsets: List[float] = []
        self._mat: Optional[np.ndarray] = None

    def add_array(self, track_id: str, wav: np.ndarray, sr: int = SR, hop_sec: float = 0.5):
        embs, times = self.matcher.fingerprint_audio(wav, sr=sr, hop_sec=hop_sec)
        for e, t in zip(embs, times):
            self.embs.append(e)
            self.track_ids.append(track_id)
            self.offsets.append(float(t))
        self._mat = None

    def add_file(self, track_id: str, audio_path: str, hop_sec: float = 0.5):
        self.add_array(track_id, load_audio_16k(audio_path), sr=SR, hop_sec=hop_sec)

    def _ensure_matrix(self) -> np.ndarray:
        if self._mat is None:
            self._mat = np.stack(self.embs, axis=0) if self.embs else np.zeros((0, 64), dtype=np.float32)
        return self._mat

    def query_array(self, wav: np.ndarray, sr: int = SR, threshold: float = 0.70, hop_sec: float = 0.5) -> Optional[Dict]:
        """Match a short query clip against the index using multi-window voting."""
        mat = self._ensure_matrix()
        if len(mat) == 0:
            return None
        t0 = time.perf_counter()
        q_embs, _ = self.matcher.fingerprint_audio(wav, sr=sr, hop_sec=hop_sec)
        sims = q_embs @ mat.T  # (Q, N)
        votes: Dict[str, List[float]] = defaultdict(list)
        best_offset: Dict[str, float] = {}
        for qi in range(sims.shape[0]):
            j = int(np.argmax(sims[qi]))
            sc = float(sims[qi, j])
            tid = self.track_ids[j]
            votes[tid].append(sc)
            if tid not in best_offset or sc == max(votes[tid]):
                best_offset[tid] = self.offsets[j]

        ranked = sorted(
            ((tid, float(np.mean(scs)), len(scs), float(np.max(scs))) for tid, scs in votes.items()),
            key=lambda x: (-x[2], -x[1]),
        )
        tid, mean_sc, n_votes, max_sc = ranked[0]
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        if max_sc < threshold:
            return {"matched": False, "best_candidate": tid, "score": round(max_sc, 4), "elapsed_ms": elapsed_ms}
        return {
            "matched": True,
            "track_id": tid,
            "score": round(mean_sc, 4),
            "max_score": round(max_sc, 4),
            "votes": n_votes,
            "offset_sec": round(best_offset[tid], 2),
            "elapsed_ms": elapsed_ms,
        }

    def query_file(self, audio_path: str, threshold: float = 0.70, hop_sec: float = 0.5) -> Optional[Dict]:
        return self.query_array(load_audio_16k(audio_path), sr=SR, threshold=threshold, hop_sec=hop_sec)

    def save(self, path: str):
        np.savez_compressed(
            path,
            embs=self._ensure_matrix(),
            track_ids=np.array(self.track_ids, dtype=object),
            offsets=np.array(self.offsets, dtype=np.float32),
        )

    def load(self, path: str):
        data = np.load(path, allow_pickle=True)
        mat = data["embs"].astype(np.float32)
        self.embs = [mat[i] for i in range(len(mat))]
        self.track_ids = [str(x) for x in data["track_ids"].tolist()]
        self.offsets = [float(x) for x in data["offsets"].tolist()]
        self._mat = mat


def main():
    ap = argparse.ArgumentParser(description="ShunyaMatch v1 — 0.54 MB Offline Audio Fingerprinter")
    ap.add_argument("query", help="Query audio file")
    ap.add_argument("--refs", nargs="+", required=True, help="Reference audio files to match against")
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    matcher = ShunyaMatch(model_path=args.model)
    idx = matcher.create_index()
    for r in args.refs:
        idx.add_file(Path(r).name, r)
    res = idx.query_file(args.query, threshold=args.threshold)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
