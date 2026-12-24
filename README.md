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

A plain `pip install say48` enables everything. Both engines run in
native code (SpeechSR C extension; NeuTTS via its vendored C runtime,
bound with ctypes) and release the GIL during calls, so multithreaded apps
can synthesize/super-resolve in parallel threads.

### Voice cloning + TTS (CLI)

```powershell
# speak from a cloned voice (.mtvx) using an embed-mode bundle that carries the GGUFs
say48 voice.mtvx "Hello there" --bundle say48.ttsrx --out out.wav
say48 voice.mtvx "Hello there" --bundle say48.ttsrx --play

# or point at a local GGUF model folder instead of a bundle
say48 voice.mtvx "Hello there" --models-dir C:\models\neutts --out out.wav
```

The NeuTTS GGUF model files are supplied by the caller at runtime: pass
`--bundle` / `--models-dir`, or set `SAY48_MODELS_DIR`. Nothing is
downloaded and no Hugging Face account/token is needed.

### Voice cloning + TTS (Python)

Clone a voice from a recording, save its vector, then speak with it:

```python
from say48 import clone_voice, VoiceTTS

# 1) clone: recording -> single-file .mtvx voice (metadata + vector together)
clone_voice("me.wav", "Every word I say in the recording.", "me.mtvx", models_dir="C:/models/neutts")

# 2) load + synthesize (48 kHz out)
tts = VoiceTTS("me.mtvx", super_resolve=True, models_dir="C:/models/neutts")
wav = tts.generate("Hello from my own computer.")
for chunk in tts.stream("Streaming too."):
    ...
```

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

## Repository layout

```
src/say48/          Python package: SR C extension + NeuTTS C-API engine + TTS/SR/bundle API + CLI
native/             SpeechSR C sources (compiled into the extension)
tools/              .ttsrx bundle tool, vendored-runtime fetcher
tests/              pytest tests
model_bundle/       Hugging Face-ready bundle metadata (large binaries are git-ignored)
.github/workflows/  CI, wheel builds, tagged releases
```

## Building

```powershell
# Python package (editable dev install; fetches the vendored NeuTTS
# native runtime — release wheels/sdists already include it)
uv pip install -e ".[dev]"
python tools/fetch_neutts_runtime.py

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
- The vendored NeuTTS Mini 1 **runtime** (native lib + text data + stock
  voices, bound via its C API in `src/say48/_neutts_engine.py`) is under the
  NeuTTS Open License 1.0 — see `src/say48/_neutts/NEUTTS_LICENSE.txt`.
- **Model weights are not MIT and are not shipped in the package.** NeuTTS
  Mini 1 weights are under the NeuTTS Open License (gated upstream at
  <https://huggingface.co/neuphonic/neutts-mini-1>); consumers supply them
  at runtime (embed-mode `.ttsrx` bundles carry them). SpeechSR weights
  come from HierSpeech++ — see `model_bundle/README.md` before
  redistributing any bundle.
