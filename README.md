# Shunya Audio Suite

A small, open, CPU-first audio AI toolkit for **English, Hindi, and Marathi** — every model trained completely from scratch, with zero API keys and no GPU needed to run.

Each model stays tiny and modular on Hugging Face, and this repo puts them all under one clean Python package so you can use them individually or chain them together (`ShunyaClean → ShunyaVAD → ShunyaSTT → ShunyaVoice`).

— Shunya Studio

Try it free: [Open in Colab](https://colab.research.google.com/github/Shunya2003/Shunya-Suite/blob/main/demo_colab.ipynb)

## What's included (All live & Apache 2.0)

| Model | Task | Size | CPU Speed (M4) | Weights (HF) |
| :--- | :--- | :---: | :---: | :--- |
| **`ShunyaVoice v1`** | EN / HI / MR Text-to-Speech | ~80 MB | Real-time CPU | [ShUnYA200/ShunyaVoice-v1](https://huggingface.co/ShUnYA200/ShunyaVoice-v1) |
| **`ShunyaSTT v1`** | EN / HI / MR Speech-to-Text + LID + LM + Punct | 24.1 MB | 67–167× RT | [ShUnYA200/ShunyaSTT-v1](https://huggingface.co/ShUnYA200/ShunyaSTT-v1) |
| **`ShunyaClean v1`** | Neural Speech Denoiser & Dereverb (`+8.0 dB` @ 0 dB) | 5.6 MB | 145× RT | [ShUnYA200/ShunyaClean-v1](https://huggingface.co/ShUnYA200/ShunyaClean-v1) |
| **`ShunyaVAD v1`** | Streaming Neural VAD + End-of-Turn (`97.4%` clean) | 0.90 MB | 400–1,990× RT | [ShUnYA200/ShunyaVAD-v1](https://huggingface.co/ShUnYA200/ShunyaVAD-v1) |
| **`ShunyaWake v1`** | Always-On *"Hey Shunya"* Wake-Word (`98.0%` unseen-voice F1) | 0.17 MB | 3,284× RT | [ShUnYA200/ShunyaWake-v1](https://huggingface.co/ShUnYA200/ShunyaWake-v1) |
| **`ShunyaFeel v1`** | EN / HI / MR Voice Emotion & Prosody (`73.8%` 6-class) | 1.8 MB | 1,832× RT | [ShUnYA200/ShunyaFeel-v1](https://huggingface.co/ShUnYA200/ShunyaFeel-v1) |
| **`ShunyaEar v1`** | 50-Class Sound Event Tagger (`71.8%` Top-1 / `91.8%` Top-5) | 3.7 MB | 1,261× RT | [ShUnYA200/ShunyaEar-v1](https://huggingface.co/ShUnYA200/ShunyaEar-v1) |
| **`ShunyaDiarize v1`** | Speaker Embeddings & Meeting Diarizer (`3.62%` EER) | 5.8 MB | 1,419× RT | [ShUnYA200/ShunyaDiarize-v1](https://huggingface.co/ShUnYA200/ShunyaDiarize-v1) |
| **`ShunyaHD v1`** | Audio Super-Resolution (`8→24 kHz`, `-31 dB` LSD) | 5.1 MB | 32.5× RT | [ShUnYA200/ShunyaHD-v1](https://huggingface.co/ShUnYA200/ShunyaHD-v1) |
| **`ShunyaMatch v1`** | Neural Audio Fingerprinter (`99.6%` clean / `96.8%` @ 5 dB) | 0.54 MB | 2,623× RT | [ShUnYA200/ShunyaMatch-v1](https://huggingface.co/ShUnYA200/ShunyaMatch-v1) |

*(Standalone repos if you only want one piece: [Shunya-audio](https://github.com/Shunya2003/Shunya-audio), [Shunya-STT](https://github.com/Shunya2003/Shunya-STT), [Shunya-VAD](https://github.com/Shunya2003/Shunya-VAD).)*

## Install

```bash
pip install "git+https://github.com/Shunya2003/Shunya-Suite.git#egg=shunya-suite[all]"
```

Or if you only want the zero-PyTorch frontend (`ShunyaClean` + `ShunyaVAD`):

```bash
pip install "git+https://github.com/Shunya2003/Shunya-Suite.git"
```

Weights download automatically from Hugging Face the first time you load a model.

## Quick start

### 1. Denoise noisy speech (`ShunyaClean`)
```python
from shunya import ShunyaClean

cleaner = ShunyaClean()
cleaner.enhance_file("noisy.wav", "clean.wav")
```

### 2. Streaming VAD + End-of-Turn (`ShunyaVAD`)
```python
from shunya import ShunyaVAD

vad = ShunyaVAD()
stream = vad.create_stream()
p_speech, p_eot = stream.step(chunk_320)  # 20 ms @ 16 kHz
```

### 3. Full noisy-audio transcription pipeline (`Clean → VAD → STT`)
```python
from shunya import ShunyaPipeline

pipe = ShunyaPipeline()
out = pipe.transcribe_file("street_recording.wav")
print(out["lang"], out["text"])
```

### 4. Text-to-Speech (`ShunyaVoice`)
```python
from shunya import ShunyaTTS

tts = ShunyaTTS()
tts.save("नमस्ते! आप कैसे हैं?", "reply.wav", lang="hi", voice="female")
```

## Coming next

- `ShunyaLM v1` (from-scratch EN / HI / MR LLM to connect all 6 audio models into a full offline Speech-to-Speech assistant)

## License

Apache 2.0 — code and weights.
