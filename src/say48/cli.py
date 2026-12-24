"""say48-sr command: super-resolve a wav file to 48 kHz.

    say48-sr input.wav output.wav

Any input rate is resampled to 16 kHz first (stateful soxr), then SpeechSR
upsamples to 48 kHz. Requires the `audio` extra: pip install "say48[audio]"
"""

import argparse
import time


def main():
    parser = argparse.ArgumentParser(description="Super-resolve audio to 48 kHz with SpeechSR.")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--no-normalize", action="store_true", help="keep the model's level")
    args = parser.parse_args()

    try:
        import soundfile as sf
    except ImportError:
        raise SystemExit('missing dependency: pip install "say48[audio]"')

    import numpy as np

    from .sr import MODEL_SR, SpeechSR

    audio, sr = sf.read(args.input, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != MODEL_SR:
        import soxr

        audio = soxr.resample(audio, sr, MODEL_SR, quality="HQ").astype(np.float32)

    model = SpeechSR(threads=args.threads)
    t0 = time.perf_counter()
    y = model.forward(audio)
    dt = time.perf_counter() - t0

    if not args.no_normalize and len(y):
        y = y / (np.max(np.abs(y)) + 1e-8) * 0.999
    sf.write(args.output, y.astype(np.float32), 48000)

    dur = len(y) / 48000
    print(
        f"say48-sr: {dur:.2f} s audio in {dt:.2f} s (RTF {dt / max(dur, 1e-8):.3f}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
