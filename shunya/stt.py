"""
ShunyaSTT v1 — 24 MB Offline Speech-to-Text for English, Hindi & Marathi.
Auto-downloads INT8 ONNX weights from Hugging Face (ShUnYA200/ShunyaSTT-v1) on first run.

Usage:
  python3 shunya_stt.py audio.wav
  python3 shunya_stt.py audio.wav --lang hi
  python3 shunya_stt.py audio.wav --fast
"""

import argparse
import gzip
import json
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np
import onnxruntime as ort
import sentencepiece as spm
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = "ShUnYA200/ShunyaSTT-v1"
ID2LANG = {0: "en", 1: "hi", 2: "mr"}
MODEL_FILES = [
    "shunya_stt_v1_int8.onnx",
    "shunya_lid_v1_int8.onnx",
    "shunya_punct_v1_int8.onnx",
    "shunya_bigram_lm.json.gz",
    "tokenizer.model",
]


def _resolve_file(filename: str, model_dir: Path, repo_id: str) -> Path:
    for cand in (model_dir / filename, model_dir / "export" / filename):
        if cand.exists():
            return cand
    downloaded = hf_hub_download(repo_id=repo_id, filename=f"export/{filename}")
    return Path(downloaded)


def _build_mel_fb(n_fft: int = 400, n_mels: int = 80, sr: int = 16000) -> torch.Tensor:
    freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    m = torch.linspace(0.0, 2595.0 * math.log10(1.0 + (sr / 2.0) / 700.0), n_mels + 2)
    f = 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    fd = f[1:] - f[:-1]
    s = f.unsqueeze(0) - freqs.unsqueeze(1)
    fb = torch.maximum(torch.zeros_like(s[:, :-2]), torch.minimum(-s[:, :-2] / fd[:-1], s[:, 2:] / fd[1:]))
    return fb * (2.0 / (f[2:] - f[:-2])).unsqueeze(0)


class _LogMelFrontend:
    def __init__(self):
        self.window = torch.hann_window(400)
        self.fb = _build_mel_fb()

    @torch.no_grad()
    def __call__(self, wav: torch.Tensor):
        spec = torch.stft(wav.float(), 400, 160, 400, window=self.window, center=True, pad_mode="reflect", return_complex=True)
        mel = torch.matmul(spec.abs().pow(2.0).transpose(1, 2), self.fb)
        log_mel = torch.log(mel.clamp_min(1e-6))
        mean = log_mel.mean(dim=1, keepdim=True)
        std = log_mel.var(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5).sqrt()
        feats = (log_mel - mean) / std
        fl = torch.tensor([feats.size(1)], dtype=torch.long)
        return feats, fl


def trim_silence(wav: np.ndarray, sr: int = 16000, pad_ms: int = 150) -> np.ndarray:
    frame = int(sr * 0.02)
    if len(wav) <= frame * 4:
        return wav
    n = len(wav) // frame
    rms = np.sqrt((wav[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-10)
    peak = float(rms.max())
    if peak < 1e-4:
        return wav
    active = np.where(rms >= max(peak * 0.04, 1e-3))[0]
    if len(active) == 0:
        return wav
    pad = int(sr * pad_ms / 1000)
    return wav[max(0, int(active[0]) * frame - pad) : min(len(wav), (int(active[-1]) + 1) * frame + pad)]


@torch.no_grad()
def wiener_denoise(wav: np.ndarray, strength: float = 1.0, floor: float = 0.08) -> np.ndarray:
    x = torch.from_numpy(wav.astype(np.float32))
    win = torch.hann_window(400)
    stft = torch.stft(x, 400, 160, 400, window=win, center=True, return_complex=True)
    power = stft.abs().pow(2.0)
    k = max(3, int(power.size(1) * 0.15))
    quiet_idx = torch.topk(power.mean(dim=0), k, largest=False).indices
    noise_psd = power[:, quiet_idx].mean(dim=1, keepdim=True)
    gain = ((power - strength * noise_psd) / (power + 1e-8)).clamp(min=floor, max=1.0)
    return torch.istft(stft * gain, 400, 160, 400, window=win, center=True, length=len(wav)).numpy()


def _build_script_masks(sp: spm.SentencePieceProcessor):
    n = sp.get_piece_size() + 1
    en_mask = np.zeros(n, dtype=bool)
    deva_mask = np.zeros(n, dtype=bool)
    en_mask[0] = deva_mask[0] = True
    for i in range(sp.get_piece_size()):
        clean = sp.id_to_piece(i).replace("\u2581", "")
        if not clean:
            en_mask[i + 1] = deva_mask[i + 1] = True
        elif all("\u0900" <= c <= "\u097F" for c in clean):
            deva_mask[i + 1] = True
        elif all(("a" <= c <= "z") or c == "'" for c in clean):
            en_mask[i + 1] = True
    return en_mask, deva_mask


def _load_beam_decoders(sp: spm.SentencePieceProcessor, lm_gz_path: Path):
    from pyctcdecode import Alphabet, BeamSearchDecoderCTC
    from pyctcdecode.language_model import AbstractLanguageModel

    class ShunyaBigramLM(AbstractLanguageModel):
        def __init__(self, u_logp, b_logp, prefixes, alpha=0.55, beta=1.2, oov_logp=-7.5, backoff=-0.4):
            self.u_logp, self.b_logp, self.prefixes = u_logp, b_logp, prefixes
            self.alpha, self.beta, self.oov_logp, self.backoff = alpha, beta, oov_logp, backoff

        @property
        def order(self) -> int:
            return 2

        def get_start_state(self):
            return "<s>"

        def score_partial_token(self, partial_token: str) -> float:
            return 0.0 if (not partial_token or partial_token in self.prefixes) else -1.0

        def score(self, prev_state, word: str, is_last_word: bool = False):
            bg = self.b_logp.get((prev_state, word))
            if bg is not None:
                lp = bg
            else:
                ug = self.u_logp.get(word)
                lp = (self.backoff + ug) if ug is not None else self.oov_logp
            return self.alpha * lp + self.beta, word

    with gzip.open(lm_gz_path, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    labels = [""] + [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    alphabet = Alphabet.build_alphabet(labels)
    decs = {}
    for lang, data in raw.items():
        u = data["u"]
        b = {tuple(k.split("\t")): v for k, v in data["b"].items()}
        prefixes = {w[:k] for w in u for k in range(1, len(w) + 1)}
        decs[lang] = BeamSearchDecoderCTC(alphabet, language_model=ShunyaBigramLM(u, b, prefixes))
    return decs


class ShunyaSTT:
    def __init__(
        self,
        model_dir: str = str(HERE),
        repo_id: str = DEFAULT_REPO,
        use_beam: bool = True,
        use_punct: bool = True,
    ):
        mdir = Path(model_dir)
        self.stt = ort.InferenceSession(str(_resolve_file("shunya_stt_v1_int8.onnx", mdir, repo_id)), providers=["CPUExecutionProvider"])
        self.lid = ort.InferenceSession(str(_resolve_file("shunya_lid_v1_int8.onnx", mdir, repo_id)), providers=["CPUExecutionProvider"])
        self.punct = ort.InferenceSession(str(_resolve_file("shunya_punct_v1_int8.onnx", mdir, repo_id)), providers=["CPUExecutionProvider"]) if use_punct else None

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(_resolve_file("tokenizer.model", mdir, repo_id)))
        self.fe = _LogMelFrontend()
        self.en_mask, self.deva_mask = _build_script_masks(self.sp)
        self.beam_decs = _load_beam_decoders(self.sp, _resolve_file("shunya_bigram_lm.json.gz", mdir, repo_id)) if use_beam else {}

    def _restore_punct(self, text: str, lang: str) -> str:
        if self.punct is None or not text.strip():
            return text
        words = text.strip().split()
        ids, spans = [], []
        for w in words:
            toks = self.sp.encode(w, out_type=int)
            if not toks:
                continue
            s = len(ids)
            ids.extend(toks)
            spans.append((w, s, len(ids) - 1))
        if not ids or len(ids) > 128:
            return text

        preds = self.punct.run(None, {"token_ids": np.array([ids], dtype=np.int64)})[0][0].argmax(axis=-1).tolist()
        pmap = {0: "", 1: ",", 2: "।" if lang == "hi" else ".", 3: "?", 4: "!"}
        out = []
        for idx, (w, s, e) in enumerate(spans):
            if lang == "en" and ((preds[s] >= 5) or idx == 0) and w:
                w = w[0].upper() + w[1:]
            if lang == "en" and w == "i":
                w = "I"
            out.append(w + pmap.get(preds[e] % 5, ""))
        return " ".join(out)

    def transcribe_array(
        self,
        wav: np.ndarray,
        sr: int = 16000,
        lang: str = "auto",
        beam_width: int = 32,
        trim: bool = True,
        denoise: bool = False,
    ) -> Dict:
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        if sr != 16000:
            wav = F.interpolate(
                torch.from_numpy(wav).view(1, 1, -1),
                size=max(1, int(round(len(wav) * 16000 / sr))),
                mode="linear",
                align_corners=False,
            ).view(-1).numpy()
        dur = len(wav) / 16000.0
        t0 = time.perf_counter()

        if denoise:
            wav = wiener_denoise(wav)
        if trim:
            wav = trim_silence(wav, sr=16000)

        feats, fl = self.fe(torch.from_numpy(wav).unsqueeze(0))
        feats_np = feats.numpy()

        detected_lang, lid_conf = lang, 1.0
        if lang == "auto" and self.lid is not None:
            lid_logits = self.lid.run(None, {"feats": feats_np})[0][0]
            e = np.exp(lid_logits - lid_logits.max())
            probs = e / e.sum()
            best_i = int(probs.argmax())
            detected_lang, lid_conf = ID2LANG[best_i], float(probs[best_i])

        logits, ol = self.stt.run(None, {"feats": feats_np, "feat_lengths": fl.numpy().astype(np.int64)})
        lg = logits[0, : int(ol[0])].copy()
        if lang != "auto" or lid_conf >= 0.90:
            if detected_lang == "en":
                lg[:, ~self.en_mask] = -1e9
            elif detected_lang in ("hi", "mr"):
                lg[:, ~self.deva_mask] = -1e9

        if detected_lang in self.beam_decs:
            m = lg.max(axis=-1, keepdims=True)
            lp = lg - m - np.log(np.exp(lg - m).sum(axis=-1, keepdims=True))
            raw_text = self.beam_decs[detected_lang].decode(lp, beam_width=beam_width).strip()
        else:
            ids = lg.argmax(axis=-1).tolist()
            out, prev = [], None
            for tok in ids:
                if tok != prev and tok != 0:
                    out.append(tok - 1)
                prev = tok
            raw_text = self.sp.decode(out).strip()

        text = self._restore_punct(raw_text, detected_lang)
        dt = time.perf_counter() - t0
        return {"text": text, "raw_text": raw_text, "lang": detected_lang, "lid_conf": lid_conf, "duration": dur, "elapsed": dt, "rtf": dt / max(dur, 1e-6)}

    def transcribe_file(self, wav_path: str, lang: str = "auto", beam_width: int = 32, trim: bool = True, denoise: bool = False) -> Dict:
        sr, raw = wavfile.read(wav_path)
        if raw.dtype == np.int16:
            wav = raw.astype(np.float32) / 32768.0
        elif raw.dtype == np.int32:
            wav = raw.astype(np.float32) / 2147483648.0
        else:
            wav = raw.astype(np.float32)
        return self.transcribe_array(wav, sr=sr, lang=lang, beam_width=beam_width, trim=trim, denoise=denoise)


def main():
    ap = argparse.ArgumentParser(description="ShunyaSTT v1 — 24 MB Offline Speech-to-Text (EN / HI / MR)")
    ap.add_argument("audio", help="Path to input WAV file")
    ap.add_argument("--lang", choices=["auto", "en", "hi", "mr"], default="auto")
    ap.add_argument("--fast", action="store_true", help="Greedy CTC only (fastest)")
    ap.add_argument("--no-punct", action="store_true", help="Disable punctuation & capitalization")
    ap.add_argument("--no-trim", action="store_true", help="Disable automatic silence trimming")
    ap.add_argument("--denoise", action="store_true", help="Enable optional Fourier Wiener filter")
    ap.add_argument("--beam-width", type=int, default=32)
    args = ap.parse_args()

    stt = ShunyaSTT(use_beam=not args.fast, use_punct=not args.no_punct)
    res = stt.transcribe_file(args.audio, lang=args.lang, beam_width=args.beam_width, trim=not args.no_trim, denoise=args.denoise)
    print(f"[{res['lang'].upper()} ({res['lid_conf']*100:.1f}%) | {res['duration']:.2f}s -> {res['elapsed']*1000:.1f}ms ({1/res['rtf']:.1f}x RT)]")
    print(res["text"])


if __name__ == "__main__":
    main()
