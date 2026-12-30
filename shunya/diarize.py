"""
ShunyaDiarize v1 — 5.8 MB Speaker Embeddings & Offline Meeting Diarizer (Apache 2.0)

Zero PyTorch required at inference — runs on pure NumPy + SciPy + ONNX Runtime CPU:
  - 1.41 ms per 2.0s speaker clip (~1,419x real-time on 1 CPU thread)
  - 192-dim L2-normalized ECAPA-TDNN speaker voiceprint (7.25% unseen-speaker EER)
  - Supports speaker verification + multi-speaker meeting diarization ("Who Spoke When")
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort

DEFAULT_HF_REPO = "ShUnYA200/ShunyaDiarize-v1"
MODEL_REL_PATH = "export/shunya_diarize_v1.onnx"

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
            for rel in (MODEL_REL_PATH, "shunya_diarize_v1.onnx"):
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


def _energy_segments(wav: np.ndarray, min_sil_sec: float = 0.4, min_sp_sec: float = 0.5) -> List[Dict[str, float]]:
    """Fallback speech segmenter when ShunyaVAD is not passed."""
    hop = 320
    n_f = len(wav) // hop
    if n_f == 0:
        return []
    rms = np.sqrt(np.mean(wav[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-10)
    thr = max(0.01, float(np.percentile(rms, 90)) * 0.12)
    active = rms >= thr
    segs: List[Dict[str, float]] = []
    i = 0
    while i < n_f:
        if active[i]:
            j = i
            while j < n_f and active[j]:
                j += 1
            s, e = i * 0.02, j * 0.02
            if segs and (s - segs[-1]["end"]) < min_sil_sec:
                segs[-1]["end"] = round(e, 3)
            elif (e - s) >= min_sp_sec:
                segs.append({"start": round(s, 3), "end": round(e, 3)})
            i = j
        else:
            i += 1
    return segs


class ShunyaDiarize:
    """5.8 MB ECAPA-TDNN speaker embedding & offline meeting diarizer."""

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
        peak = np.abs(wav).max()
        if peak > 1e-6:
            wav = wav / peak
        n_frames = (len(wav) - N_FFT) // HOP + 1
        stride = wav.strides[0]
        frames = np.lib.stride_tricks.as_strided(wav, shape=(n_frames, N_FFT), strides=(HOP * stride, stride))
        spec = np.fft.rfft(frames * self.win, n=N_FFT, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = np.log(np.maximum(self.mel_fb @ power.T, 1e-7)).astype(np.float32)
        mel = mel - mel.mean(axis=-1, keepdims=True)
        return mel[None, :, :]

    def embed(self, wav: np.ndarray, sr: int = SR) -> np.ndarray:
        """Compute 192-dim L2-normalized speaker embedding."""
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if sr != SR:
            n_out = max(1, int(round(len(wav) * SR / sr)))
            wav = np.interp(
                np.linspace(0.0, len(wav) - 1, n_out, dtype=np.float32),
                np.arange(len(wav), dtype=np.float32),
                wav,
            ).astype(np.float32)
        emb = self.sess.run(None, {"mel": self._extract_mel(wav)})[0][0]
        norm = float(np.linalg.norm(emb)) + 1e-8
        return (emb / norm).astype(np.float32)

    def similarity(self, wav1: np.ndarray, wav2: np.ndarray, sr: int = SR) -> float:
        """Cosine similarity in [-1, 1] between two audio clips."""
        return float(np.dot(self.embed(wav1, sr=sr), self.embed(wav2, sr=sr)))

    def diarize_array(
        self,
        wav: np.ndarray,
        sr: int = SR,
        vad=None,
        num_speakers: Optional[int] = None,
        distance_threshold: float = 0.55,
    ) -> List[Dict]:
        """Diarize a recording into [{'start', 'end', 'speaker'}, ...] turns."""
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if sr != SR:
            n_out = max(1, int(round(len(wav) * SR / sr)))
            wav = np.interp(
                np.linspace(0.0, len(wav) - 1, n_out, dtype=np.float32),
                np.arange(len(wav), dtype=np.float32),
                wav,
            ).astype(np.float32)

        segs = vad.get_speech_timestamps(wav) if vad is not None else _energy_segments(wav)
        if not segs:
            return []
        if len(segs) == 1:
            return [{**segs[0], "speaker": "SPEAKER_00"}]

        embs = []
        for s in segs:
            a, b = int(s["start"] * SR), int(s["end"] * SR)
            embs.append(self.embed(wav[a:b], sr=SR))
        X = np.stack(embs, axis=0)

        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import pdist

        dists = pdist(X, metric="cosine")
        Z = linkage(dists, method="average")
        if num_speakers is not None and num_speakers >= 1:
            labels = fcluster(Z, t=num_speakers, criterion="maxclust")
        else:
            labels = fcluster(Z, t=distance_threshold, criterion="distance")

        # Relabel speakers in order of first appearance (SPEAKER_00, SPEAKER_01, ...)
        remap: Dict[int, str] = {}
        turns: List[Dict] = []
        for s, lbl in zip(segs, labels):
            lbl = int(lbl)
            if lbl not in remap:
                remap[lbl] = f"SPEAKER_{len(remap):02d}"
            spk = remap[lbl]
            if turns and turns[-1]["speaker"] == spk and (s["start"] - turns[-1]["end"]) < 0.6:
                turns[-1]["end"] = s["end"]
            else:
                turns.append({"start": s["start"], "end": s["end"], "speaker": spk})
        return turns

    def diarize_file(
        self,
        audio_path: str,
        vad=None,
        num_speakers: Optional[int] = None,
        distance_threshold: float = 0.55,
    ) -> List[Dict]:
        return self.diarize_array(
            load_audio_16k(audio_path),
            sr=SR,
            vad=vad,
            num_speakers=num_speakers,
            distance_threshold=distance_threshold,
        )


def main():
    ap = argparse.ArgumentParser(description="ShunyaDiarize v1 — 5.8 MB Speaker Embeddings & Diarizer")
    ap.add_argument("audio", help="Audio file to diarize (or first clip for --compare)")
    ap.add_argument("--compare", default=None, help="Second audio file to verify if same speaker")
    ap.add_argument("--num-speakers", type=int, default=None, help="Optional known number of speakers")
    ap.add_argument("--model", default=None, help="Optional local path to shunya_diarize_v1.onnx")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    d = ShunyaDiarize(model_path=args.model)
    if args.compare:
        sim = d.similarity(load_audio_16k(args.audio), load_audio_16k(args.compare))
        print(f"Cosine similarity: {sim:.4f} ({'SAME speaker' if sim >= 0.45 else 'DIFFERENT speakers'})")
        return

    t0 = time.perf_counter()
    turns = d.diarize_file(args.audio, num_speakers=args.num_speakers)
    elapsed = (time.perf_counter() - t0) * 1000
    if args.json:
        print(json.dumps({"elapsed_ms": round(elapsed, 1), "turns": turns}, indent=2))
    else:
        print(f"Diarized in {elapsed:.1f} ms ({len(turns)} turns):")
        for t in turns:
            print(f"  [{t['speaker']}] {t['start']:6.2f}s -> {t['end']:6.2f}s")


if __name__ == "__main__":
    main()
