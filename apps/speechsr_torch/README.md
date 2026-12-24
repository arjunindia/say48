# SpeechSR-48k (from HierSpeech++)

Minimal setup of the SpeechSR super-resolution model only (no TTS, TTV, VC or
style encoder) from https://github.com/sh-lee-prml/HierSpeechpp.

Model: 16 kHz -> 48 kHz, ~0.13 M params, checkpoint `speechsr48k/G_100000.pth`
(trained on MSSS, Expresso, VCTK).

## Contents

```
speechsr48k/          # speechsr.py, config.json, G_100000.pth (copied verbatim)
alias_free_torch/     # vendored dependency (Apache 2.0)
activations.py        # \
commons.py            #  | root-level modules required by speechsr.py
modules.py            #  |
transforms.py         #  |
utils.py              # /  (config + checkpoint loading)
run_speechsr.py       # minimal CPU/GPU inference script with RTF timing
```

## Environment

Uses the shared venv at `..\.venv` (torch 2.2.0). Extra packages needed:
`torchaudio==2.2.0`, `einops`, `timm`.

## Run

```
..\.venv\Scripts\python.exe run_speechsr.py --input_speech C:\Users\arjun\Downloads\neutts_mini_1.wav
```

Output is written to `SR_results/<name>_48k.wav`.

## Streaming (overlap-save)

`streaming_speechsr.py` implements chunked inference without touching the
architecture: each window is processed with left/right context and only the
central core is emitted (no crossfading). Input resampling (24 kHz -> 16 kHz)
uses a stateful `soxr` stream so filter state and phase carry across chunks.

```python
from streaming_speechsr import StreamingSpeechSR, load_speechsr

sr = StreamingSpeechSR(load_speechsr(), input_sr=24000, core_ms=80, left_ms=5, right_ms=5)
out48 = sr.process(chunk_24k)   # 48 kHz samples, possibly empty
tail = sr.flush()
```

`streaming_experiment.py` compares it against full-utterance inference.

Measured (10 s of speech, CPU, 8 threads):

| config (core/left/right) | SNR vs full | RTF | speed |
|---|---|---|---|
| 80/2/2 ms | 49.52 dB | 0.56 | 1.8x |
| 80/5/5 ms | 49.52 dB | 0.57 | 1.8x |
| 80/10/10 ms | 49.53 dB | 0.63 | 1.6x |
| 80/20/20 ms | 49.54 dB | 0.78 | 1.3x |
| 40/20/20 ms | 49.51 dB | 1.03 | 1.0x |
| 160/20/20 ms | 49.61 dB | 0.57 | 1.7x |

Findings:
- 2 ms of context already matches full-utterance output; the conv-only
  receptive-field estimate (~2.3 ms at 48 kHz) is the right order of magnitude.
- The residual ~49 dB difference is float32 accumulation noise, not a boundary
  artifact: in float64 the same windowed pass matches full inference at
  222 dB (max error 3e-11). There is no lag/alignment error.
- RTF grows with the context/lookahead ratio; 80/5/5 or 160/5/5 keeps ~1.8x
  realtime on this CPU. First output after core+right (85 ms at 80/5/5).
