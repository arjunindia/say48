"""say48-clone: clone a voice from a recording into a .mtvx file.

    say48-clone ref.wav "exact words spoken in the recording" out.mtvx --bundle say48.ttsrx
    say48-clone ref.wav "..." out.mtvx --models-dir C:\\models\\neutts

Needs the NeuTTS GGUF model files (including the voice encoder) at runtime
via --bundle, --models-dir, or $SAY48_MODELS_DIR. Nothing is downloaded.
Only clone voices you have permission to clone.
"""

import argparse


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="say48-clone",
        description="Clone a voice from a recording and save a .mtvx voice file.",
    )
    p.add_argument("audio", help="reference recording (wav, best 5-8s of clean speech)")
    p.add_argument("transcript", help="exact words spoken in the recording")
    p.add_argument("out", help="output voice file (.mtvx recommended, or .mtv)")
    p.add_argument("--bundle", help="embed-mode .ttsrx bundle supplying the NeuTTS GGUF models (incl. encoder)")
    p.add_argument("--models-dir", help="folder with the NeuTTS GGUF model files (or $SAY48_MODELS_DIR)")
    p.add_argument("--name", default=None, help="voice name (default: output filename stem)")
    p.add_argument("--language", default="en", help="recording language (default: en)")
    p.add_argument("--seed", type=int, default=None, help="engine seed")
    args = p.parse_args(argv)

    from .bundle import load_bundle
    from .tts import clone_voice

    models_dir = args.models_dir
    encoder_path = None
    if args.bundle:
        bundle = load_bundle(args.bundle)
        models_dir = models_dir or (str(bundle.models_dir) if bundle.models_dir else None)
        encoder_path = str(bundle.encoder_file) if bundle.encoder_file else None

    out = clone_voice(
        args.audio,
        args.transcript,
        args.out,
        language=args.language,
        name=args.name,
        seed=args.seed,
        models_dir=models_dir,
        encoder_path=encoder_path,
    )
    print(f"saved voice: {out}")


if __name__ == "__main__":
    main()
