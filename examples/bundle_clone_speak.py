"""Load a .ttsrx bundle -> clone a voice -> save .mtvx -> wait 1 s -> speak from it.

Run with a Python that has say48[tts] installed (e.g. the repo's neutts venv):
    apps\\neutts\\.venv\\Scripts\\python.exe examples\\bundle_clone_speak.py
"""

import time
from pathlib import Path

from say48 import VoiceTTS, clone_voice, load_bundle, wav_bytes

REPO = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO / "model_bundle" / "say48.ttsrx"
DOWNLOADS = Path(r"C:\Users\arjun\Downloads")

REF_WAV = DOWNLOADS / "testau.wav"
TRANSCRIPT = (
    "There are times when it's better not to pursue romance, and this is one of them. "
    "Love will be bitter now, unhappy, and unsatisfying. "
    "It is preferable to be without a romantic partner now than to be embroiled in a "
    "bitter battle of emotions."
)
MTVX_OUT = DOWNLOADS / "bo.mtvx"
TEXT = "Hello, I was cloned from the bundle, and now I am speaking from a single mtvx file."


def main():
    # 1) load the bundle (extracts GGUFs + SR weights to the local cache)
    bundle = load_bundle(BUNDLE_PATH)
    print(f"bundle loaded: models in {bundle.models_dir}")

    # 2) clone a voice from the reference recording, save the .mtvx to Downloads.
    # The cloning encoder is inside the bundle; clone_voice uses it for the
    # clone, then closes its engine — synthesis below never loads it.
    clone_voice(
        REF_WAV, TRANSCRIPT, MTVX_OUT,
        language="en", name="BO", models_dir=bundle.models_dir,
        encoder_path=bundle.encoder_file,
    )
    print(f"cloned voice saved: {MTVX_OUT} ({MTVX_OUT.stat().st_size} bytes)")

    # 3) wait a second (e.g. let the file settle / hand off to another process)
    time.sleep(1)

    # 4) load the .mtvx from disk and synthesize a sentence (48 kHz via SpeechSR)
    tts = VoiceTTS(MTVX_OUT, models_dir=bundle.models_dir, super_resolve=True, seed=7)
    wav = tts.generate(TEXT)
    out_wav = DOWNLOADS / "bo_from_mtvx.wav"
    out_wav.write_bytes(wav_bytes(wav, tts.sample_rate))
    tts.close()
    print(f"synthesized {len(wav)} samples @ {tts.sample_rate} Hz -> {out_wav}")


if __name__ == "__main__":
    main()
