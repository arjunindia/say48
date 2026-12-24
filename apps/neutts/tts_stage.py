"""Stage 1 of the say48 pipeline: synthesize text to a 24 kHz wav with NeuTTS Mini 1.

Long text is split into sentences and each one is inferred separately (the
engine has no batch API, so they run one after another), joined by a short gap.
This keeps every generation short, which stops the voice drifting on long text.

Run with the NeuTTS venv:
    neuTTS_Mini\\.venv\\Scripts\\python.exe tts_stage.py --speaker BO --text "..." --out out.wav
"""

import argparse
import json
import os
import random
import time

import numpy as np
import soundfile as sf
from neutts import NeuTTSMini
from sentences import split_sentences

BASE = os.path.dirname(os.path.abspath(__file__))
VOICES_JSON = os.path.join(BASE, "voices.json")


def load_voices():
    if not os.path.exists(VOICES_JSON):
        return {}
    with open(VOICES_JSON, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-split", action="store_true", help="infer the whole text at once")
    parser.add_argument("--gap-ms", type=float, default=100, help="silence between sentences")
    parser.add_argument("--models-dir", default=None, help="folder with the NeuTTS GGUF files")
    parser.add_argument("--voice-file", default=None, help="a .mtv voice file (instead of voices.json)")
    parser.add_argument("--voice-transcript", default=None, help="what the voice recording says")
    parser.add_argument("--language", default=None, help="voice/text language, e.g. en")
    args = parser.parse_args()

    voices = load_voices()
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

    # One seed for the whole run: with the same seed every sentence keeps the
    # same voice character (each call would otherwise draw a random seed).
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
    parts = []
    t0 = time.perf_counter()
    for k, sentence in enumerate(sentences, 1):
        if k > 1 and len(gap):
            parts.append(gap)
        parts.append(np.asarray(tts.infer(sentence, speaker=args.speaker), dtype=np.float32))
        print(f"[tts]   {k}/{len(sentences)}: {sentence[:60]!r}")
    wav = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    dt = time.perf_counter() - t0

    sf.write(args.out, wav, tts.sample_rate)
    dur = len(wav) / tts.sample_rate
    print(
        f"[tts] {args.speaker}: {len(sentences)} sentence(s), {dur:.2f} s audio in {dt:.2f} s "
        f"(RTF {dt / max(dur, 1e-8):.3f}) -> {args.out}"
    )


if __name__ == "__main__":
    main()
