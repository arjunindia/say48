# say48

**Speech that runs on your own device:** NeuTTS Mini 1 text-to-speech, super-resolved
to 48 kHz by a hand-written C/AVX2 port of the HierSpeech++ SpeechSR-48k generator —
no PyTorch, no GPU, small memory footprint, ~5x realtime on a desktop CPU.

```
text ──> NeuTTS Mini 1 (GGUF, 24 kHz, sentence-split) ──> SpeechSR-48k (16 kHz -> 48 kHz) ──> 48 kHz wav / speakers
```

## Highlights

- **Native SR engine** (`native/`): the 0.13M-parameter generator in C with AVX2 +
  OpenMP kernels (cache-tiled register-blocked convs, polyphase alias-free FIRs,
  AVX2 Snake activation). Measured on an i5-12450H:
  - offline RTF **0.18** (5.5x realtime) vs 0.49 for PyTorch
  - streaming RTF **0.24** at **24 MB peak RSS** (vs ~1.6 GB for torch)
  - per-stage parity vs torch: **≥116 dB SNR**
- **Installable Python package** (`say48`): a CPython extension wrapping the same C
  code, with a streaming API. See Quick start.
- **Persistent runtime** (`apps/`): a named-pipe daemon keeps both models warm
  (warm-request overhead ~20 ms), splits text by sentence (one shared seed, so the
  voice doesn't drift), and overlaps TTS with super-resolution.
- **`.ttsrx` bundles**: voice + SR weights (+ optionally the GGUFs) in one
  checksummed file (`tools/ttsrx.py`).

## Quick start (Python package — SR engine)

```powershell
pip install say48-0.1.0-cp312-cp312-win_amd64.whl   # from a GitHub Release, see docs/RELEASING.md
```

```python
import numpy as np
from say48 import SpeechSR, StreamingSpeechSR

sr = SpeechSR()                       # weights ship inside the wheel
y48 = sr.forward(x16)                 # 16 kHz float32 mono -> 48 kHz float32

stream = StreamingSpeechSR(input_sr=24000)   # e.g. NeuTTS output
out = stream.process(chunk24)                # stable 48 kHz samples
tail = stream.flush()
```

Command line (needs the `audio` extra):

```powershell
pip install "say48[audio]"
say48-sr input.wav output.wav
```

### Voice cloning + TTS (needs the `tts` extra)

Clone a voice from a recording, save its vector, then speak with it — the same
shape as other TTS integrations (load once, `generate(text, voice_id)`):

```python
from say48 import clone_voice, VoiceTTS

# 1) clone: recording -> single-file .mtvx voice (metadata + vector together)
clone_voice("me.wav", "Every word I say in the recording.", "me.mtvx")

# 2) load + synthesize (48 kHz out)
tts = VoiceTTS("me.mtvx", super_resolve=True)
wav = tts.generate("Hello from my own computer.")
tts.create_voice_from_wav("bob.wav", "bob.mtv", "Bob's transcript...")
for chunk in tts.stream("Streaming too."):
    ...
```

Requires accepting the NeuTTS licence on Hugging Face and an `HF_TOKEN`.
Only clone voices you have permission to clone.

### Importing a `.ttsrx` bundle

```python
from say48 import load_bundle

bundle = load_bundle("say48.ttsrx")     # extracts to a cache, resolves all paths
sr = bundle.speech_sr()                 # SpeechSR from the bundled weights
tts = bundle.voice_tts(super_resolve=True)  # NeuTTS from the bundled GGUFs (+ voice, if any)
wav = tts.generate("Hello there.")
```

Bundles are created/inspected with `tools/ttsrx.py` (`make`/`inspect`/`verify`);
a ready-to-upload example lives in `model_bundle/`.

## Full TTS stack (apps/)

```powershell
# one-shot: speak + super-resolve to a wav
.venv\Scripts\python.exe apps\say48.py BO "Hello there." --out hello_48k.wav

# realtime playback
.venv\Scripts\python.exe apps\say48.py BO "Hello there." --play

# warm daemon (models stay loaded)
.venv\Scripts\python.exe apps\say48ctl.py say BO "Hello there." --play
.venv\Scripts\python.exe apps\say48ctl.py status
```

Voices: 22 stock NeuTTS voices (`amelia`, `oscar`, ...) plus locally cloned voices
registered in `apps/neutts/voices.json`. Cloned voice files (`.mtv`/`.mtvx`) are
git-ignored and never shipped in bundles — create your own with
`say48.clone_voice()` (see below).

## Repository layout

```
src/say48/          Python package: CPython extension (_sr.c) + wrapper (sr.py) + CLI
native/             SpeechSR in C (sr.c/sr.h), standalone sr_native CLI + DLL, exported weights
apps/               TTS app (NeuTTS stages/workers), torch reference SR, daemon + clients
tools/              .ttsrx bundle tool, weight exporter, torch<->C parity harness
bench/              RTF / RSS measurement harness
tests/              pytest smoke tests for the package
model_bundle/       Hugging Face-ready bundle (see its README); large binaries are git-ignored
experiments/        earlier FastWave experiments (not part of the shipped stack)
docs/               design plan and release guide
.github/workflows/  CI, wheel builds, tagged releases (wheels attached to GitHub Releases)
```

## Building

```powershell
# Python package (editable dev install)
uv pip install -e ".[dev,audio]"

# Native standalone executable + DLL (CMake/MSVC shown; Ninja/Clang also work)
cmake -S native -B native/build -G "Visual Studio 17 2022" -A x64
cmake --build native/build --config Release
```

## Releases

Push a `vX.Y.Z` tag matching `pyproject.toml` and GitHub Actions builds wheels for
Windows/Linux/macOS (cp310–cp313) and attaches them to the GitHub Release, ready for
`pip install <wheel-url>`. Details: [docs/RELEASING.md](docs/RELEASING.md).

## Licensing / weights

- This repository's **code** is MIT (see `LICENSE`).
- **Model weights are not MIT.** NeuTTS Mini 1 weights are under the NeuTTS Open
  License (gated upstream at <https://huggingface.co/neuphonic/neutts-mini-1>) and
  SpeechSR weights come from HierSpeech++ — see `model_bundle/README.md` before
  redistributing any bundle.
