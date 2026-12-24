# say48

This project utilizes NeuTTS Mini 1, a new (as of 24 december 2026, Merry christmas btw) tts model that is surprisingly impressive for it's weight class, to provide TTS bindings for python, and a small cli tool to test it.

This project is more or less a wrapper over the [Original](https://github.com/neuphonic/neutts) library. So, why?

It provides some things over the neutts provided tools:
1. A much easier way to use the library, by unifying the weights into a custom format (which literally just unpacks into the old GGUFs they provide.) This means you download or ask the user using your app that's using this library to download one file from huggingface and put it or load it in your app. Very easy. This also means...
2. removing huggingface as a dependency, and instead loads the weight dynamically with the api.
3. A custom format for the voice cloning. The existing mtv, when loading , also asks for the original transcript of the voice sentence used to clone the voice. So I just keep the transcript bundled with the voice in that format, so you just have to enter it during the voice clone file generation.
4. Some adjustments I added. Mainly, instead of the original inference converting the full text into speech, it splits by sentences. Why? I saw that the model breaks/drifts in long inputs. Like the text says one thing but the speech skips some words and fills the end with garbled sounds.
5. And a major addition is - upsampling. The original model outputs 24KHz (24000 samples), which is fine, but sounds dull to me. For good audio quality you usually want more than 44KHz ([Read here](https://en.wikipedia.org/wiki/44,100_Hz)).  And it's expected from models this size. I think only in the billion parameter tts models do we see 48KHz outputs (For example, VoxCPM2 AudioVAE upsamples and outputs at 48KHz but it's a model that needs close to 8 GB of RAM to run). So as a, maybe compromise, but it really does work, way, adds a GAN based upsampler as the final stage of the output.
6. Supports both offline and streaming execution

With all that changes, this runtime still very easily runs the model on cpu at close to 0.2 RTF on an i5 CPU. 

Oh I forgot to mention, this is x86 arch only for now, and only in processors that support AVX2. Hard requirement, for the inference speed (and my usecase really). Don't wanna add any AI slop I can't test and verify myself to this code since I dont have an apple silicon machine available.

Since the code for the tts just comes from [https://github.com/neuphonic/neutts](https://github.com/neuphonic/neutts), just look there for the documentation about how the TTS part works.

For the Super Resolution / upsampling part:

This upsampling part uses code (and model) from [https://github.com/sh-lee-prml/HierSpeechpp](https://github.com/sh-lee-prml/HierSpeechpp). That is a TTS model, and a research project. But most importantly has an "speechsr48k", a model based on https://github.com/NVIDIA/BigVGAN I believe. The model checkpoint they provide is just 1.64 MB and runs at 0.5 RTF using PyTorch CPU. There were some issues though, first is that torch dependency. The native/ folder in this repo deals with that by just copying their inference code to plain C. The C code uses AVX2 instructions and OpenMP, so it's fast. Another issue is that the model isn't a streaming one, but it doesnt matter really, we can just upsample each chunk as they come and the model with the new inference code is so fast it just works and keeps the RTF at 0.2.

For the custom ttsrx format, it's just a bundle with all the files including the 3 model weights needed for the TTS and the super resolution model together. On runtime it just gets extracted to the windows cache folder and used in inference.

For the custom mtvx format, it just has the mtv file of the copied voice and the entered transcript of the voice bundled together.

So yeah this project doesnt do anything super special, but is still super useful.


## Quick start

```powershell
pip install say48-0.1.0-cp312-cp312-win_amd64.whl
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

### Voice cloning + TTS (CLI)

```powershell
# speak from a cloned voice (.mtvx) using an embed-mode bundle that carries the GGUFs
say48 voice.mtvx "Hello there" --bundle say48.ttsrx --out out.wav
say48 voice.mtvx "Hello there" --bundle say48.ttsrx --play

# or point at a local GGUF model folder instead of a bundle
say48 voice.mtvx "Hello there" --models-dir C:\models\neutts --out out.wav
```

Supply the NeuTTS GGUF model at runtime: pass
`--bundle` / `--models-dir`, or set `SAY48_MODELS_DIR`.

### Voice cloning + TTS (Python)

Clone a voice from a recording, save its vector, then speak with it:

```python
from say48 import clone_voice, VoiceTTS

# 1) clone: recording -> single-file .mtvx voice file.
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

Bundles can be created/inspected with `tools/ttsrx.py`

## Licensing / weights

- This repository's code is MIT (see `LICENSE`).
- The vendored NeuTTS Mini 1 runtime is under the NeuTTS Open License 1.0.
- **Model weights are not MIT and are not shipped in the package.** NeuTTSMini 1 weights are under the NeuTTS Open License (gated upstream at <https://huggingface.co/neuphonic/neutts-mini-1>)
- SpeechSR weights and code come from HierSpeech++ at https://github.com/sh-lee-prml/HierSpeechpp which is MIT Licensed.
