"""Stream NeuTTS Mini 1 output as raw float32 mono 24 kHz on stdout.

Long text is split into sentences and each one is inferred separately (the
engine has no batch API, so they run one after another), joined by a short gap.
This keeps every generation short, which stops the voice drifting on long text.

Logs go to stderr so stdout stays a clean audio pipe.

Run with the NeuTTS venv:
    neuTTS_Mini\\.venv\\Scripts\\python.exe tts_stream_stage.py --speaker BO --text "..."
"""

import argparse
import json
import os
import random
import sys

import numpy as np
from neutts import NeuTTSMini
from sentences import split_sentences

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-split", action="store_true", help="infer the whole text at once")
    parser.add_argument("--gap-ms", type=float, default=100, help="silence between sentences")
    parser.add_argument("--models-dir", default=None, help="folder with the NeuTTS GGUF files")
    parser.add_argument("--voice-file", default=None, help="a .mtv voice file (instead of voices.json)")
    parser.add_argument("--voice-transcript", default=None, help="what the voice recording says")
    parser.add_argument("--language", default=None, help="voice/text language, e.g. en")
    args = parser.parse_args()

    audio_out = sys.stdout.buffer
    sys.stdout = sys.stderr  # keep the pipe clean: library logs go to stderr

    voices = {}
    voices_json = os.path.join(BASE, "voices.json")
    if os.path.exists(voices_json):
        with open(voices_json, encoding="utf-8") as f:
            voices = json.load(f)

    if args.voice_file:
        if not args.voice_transcript:
            raise SystemExit("--voice-file needs --voice-transcript")
    elif args.speaker not in NeuTTSMini.SPEAKERS and args.speaker not in voices:
        raise SystemExit(
            f"unknown speaker {args.speaker!r}\n"
            f"stock voices : {', '.join(NeuTTSMini.SPEAKERS)}\n"
            f"cloned voices: {', '.join(voices) or '(none)'}"
        )

    sentences = [args.text] if args.no_split else split_sentences(args.text)
    if not sentences:
        raise SystemExit("empty text")

    seed = args.seed if args.seed is not None else random.randint(0, 2**32 - 1)
    print(f"[tts] seed {seed}")
    tts = NeuTTSMini(seed=seed, backbone_repo=args.models_dir) if args.models_dir else NeuTTSMini(seed=seed)
    if args.voice_file:
        tts.add_voice(
            args.speaker, args.voice_file, args.voice_transcript, language=args.language
        )
    elif args.speaker in voices:
        v = voices[args.speaker]
        tts.add_voice(
            args.speaker,
            os.path.join(BASE, v["file"]),
            v["transcript"],
            language=v.get("language"),
        )

    gap = np.zeros(int(tts.sample_rate * args.gap_ms / 1000), dtype=np.float32)
    n = 0
    for k, sentence in enumerate(sentences, 1):
        print(f"[tts]   {k}/{len(sentences)}: {sentence[:60]!r}")
        if k > 1 and len(gap):
            audio_out.write(gap.tobytes())
        for chunk in tts.infer_stream(sentence, speaker=args.speaker):
            a = np.asarray(chunk, dtype=np.float32).reshape(-1)
            audio_out.write(a.tobytes())
            audio_out.flush()
            n += len(a)
    print(f"[tts] streamed {n / tts.sample_rate:.2f} s at {tts.sample_rate} Hz")


if __name__ == "__main__":
    main()
