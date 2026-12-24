# NeuTTS Mini 1

Local setup of [neuphonic/neutts-mini-1](https://huggingface.co/neuphonic/neutts-mini-1)
using the official `neutts` Python package (GGUF C++ engine, no PyTorch/GPU).

## Environment

Isolated venv (numpy>=2, which conflicts with the FastWave/HierSpeech env):

```
.venv\Scripts\python.exe      # Python 3.12, neutts 2.0.0
```

## Model

The HF repo is gated: accept the licence on the model page and be logged in
(`hf auth login` or `HF_TOKEN`). This machine already has a token, and the
first run downloaded the files into the Hugging Face cache.

## Run

```
.venv\Scripts\python.exe say.py
```

`say.py` synthesizes one English sentence with the `amelia` voice, prints the
RTF, and writes `hello.wav` (24 kHz mono).

Measured here: 4.64 s of audio in 0.39 s -> RTF 0.084 (~12x realtime) on CPU.

## Notes

- Other voices/languages: `tts.infer(text, speaker="jonas", language="de")`.
  Japanese also needs a 107 MB dictionary download.
- Voice cloning: `tts.add_voice("me", "rec.wav", transcript_text)` downloads a
  50 MB voice encoder the first time.
- Telemetry: anonymous usage counts are on by default; set
  `NEUTTS_TELEMETRY=0` to disable.
