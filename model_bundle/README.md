---
license: other
license_name: neutts-open-license-1.1
base_model: neuphonic/neutts-mini-1
pipeline_tag: text-to-speech
tags:
- text-to-speech
- speech-super-resolution
- gguf
- quantized
- on-device
- avx2
language:
- en
- fr
- de
- es
- pt
- it
- ko
- zh
- ja
---

# say48 model bundle

A self-contained model bundle for the **say48** runtime: NeuTTS Mini 1 quantized
GGUF weights for text-to-speech, plus HierSpeech++ SpeechSR-48k super-resolution
weights exported for the native C engine (16 kHz → 48 kHz). Everything is meant
to be consumed by the [say48 code repository](https://github.com/arjunindia/say48)
(Python package `say48` + `apps/`), not by a generic GGUF runner.

## Contents

| file | what |
|---|---|
| `say48.ttsrx` | Self-contained portable bundle (zip): backbone, decoder **and cloning encoder** GGUFs + SR weights with a hashed manifest — picking this one file is enough for both speaking and cloning |
| `neutts-backbone-q8_0.gguf`, `neutts-decoder-q8_0.gguf` | NeuTTS Mini 1 speech model (q8_0), upstream `neuphonic/neutts-mini-1` |
| `neutts-voice-encoder-q8_0.gguf` | Voice-cloning encoder (only needed to create *new* voices) |
| `config.json` | Upstream NeuTTS config |
| `sr/speechsr_f32.bin`, `sr/speechsr_f32.txt` | SpeechSR-48k generator, fp32 export for the C engine |
| `sr/G_100000.pth`, `sr/config.json` | Original HierSpeech++ checkpoint (provenance) |
| `manifest.json`, `SHA256SUMS` | File hashes and component metadata |

No cloned voice files ship in this bundle — use a built-in stock voice
(`amelia`, `oscar`, ...), or clone your own with `say48.clone_voice()`.

## Usage

```powershell
# from the say48 code repo:
python apps\say48.py amelia "Hello there." --bundle model_bundle\say48.ttsrx --out hello_48k.wav
python tools\ttsrx.py verify model_bundle\say48.ttsrx --check-refs
```

Or use the Python library directly for super-resolution:

```python
import numpy as np
from say48 import SpeechSR
y48 = SpeechSR().forward(x16)   # 16 kHz float32 -> 48 kHz float32
```

## Performance (i5-12450H, CPU, 8 threads)

- SpeechSR C engine: RTF **0.18** offline / **0.24** streaming, ~24 MB peak RSS
  (PyTorch reference: RTF 0.49, ~1.6 GB). Parity vs torch ≥116 dB SNR per stage.
- NeuTTS Mini 1: RTF ≈ 0.08 (≈12x realtime), audio at 24 kHz before SR.

## Licenses

- **NeuTTS Mini 1 weights**: NeuTTS Open License 1.1 — the original model's
  licence, included in full as `LICENSE` (same terms as
  [neuphonic/neutts-mini-1](https://huggingface.co/neuphonic/neutts-mini-1)).
- **SpeechSR weights**: from HierSpeech++ (upstream terms apply).
- **say48 code**: MIT.

`manifest.json` records SHA-256 hashes for every file, so integrity can be
verified after download (`sha256sum -c SHA256SUMS`).
