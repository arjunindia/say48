"""say48 command: speak text with a cloned voice (.mtvx).

    say48 voice.mtvx "Hello there" --bundle say48.ttsrx --out out.wav
    say48 voice.mtvx "Hello there" --bundle say48.ttsrx --play

The voice is a local .mtvx (or .mtv) file. NeuTTS GGUF model files are
supplied at runtime via --bundle (embed-mode .ttsrx), --models-dir, or
$SAY48_MODELS_DIR. Nothing is downloaded.
"""

import argparse
import sys
from pathlib import Path


def _play(samples, sample_rate):
    try:
        import sounddevice as sd
    except ImportError as e:
        raise SystemExit(
            "playback needs the 'sounddevice' package (pip install sounddevice)"
        ) from e
    sd.play(samples, sample_rate)
    sd.wait()


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="say48",
        description="Speak text with a cloned NeuTTS voice and save/play the result.",
    )
    p.add_argument("voice", help="path to a .mtvx/.mtv voice file")
    p.add_argument("text", help="text to speak")
    p.add_argument("--out", help="write a 16-bit PCM wav here")
    p.add_argument("--play", action="store_true", help="play the audio out loud")
    p.add_argument("--bundle", help="embed-mode .ttsrx bundle supplying the NeuTTS GGUF models (+ SR weights)")
    p.add_argument("--models-dir", help="folder with the NeuTTS GGUF model files (or $SAY48_MODELS_DIR)")
    p.add_argument("--no-sr", action="store_true", help="keep 24 kHz NeuTTS output (default: super-resolve to 48 kHz)")
    p.add_argument("--seed", type=int, default=None, help="fixed seed for reproducible output")
    args = p.parse_args(argv)

    if not args.out and not args.play:
        p.error("choose an output: --out <file.wav> and/or --play")

    from .bundle import load_bundle
    from .tts import VoiceTTS

    models_dir = args.models_dir
    if args.bundle:
        bundle = load_bundle(args.bundle)
        # explicit --models-dir wins over the bundle (useful for reference bundles)
        models_dir = models_dir or (str(bundle.models_dir) if bundle.models_dir else None)

    tts = VoiceTTS(
        args.voice,
        super_resolve=not args.no_sr,
        seed=args.seed,
        models_dir=models_dir,
    )
    try:
        wav = tts.generate(args.text)
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            from .tts import float_to_pcm16
            import wave

            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(tts.sample_rate)
                wf.writeframes(float_to_pcm16(wav))
            print(f"wrote {out} ({len(wav) / tts.sample_rate:.2f}s @ {tts.sample_rate} Hz)")
        if args.play:
            _play(wav, tts.sample_rate)
    finally:
        tts.close()


if __name__ == "__main__":
    main()
