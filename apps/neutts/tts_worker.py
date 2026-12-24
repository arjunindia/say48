"""Long-lived NeuTTS Mini 1 worker for say48d.

One JSON job per line on stdin, one JSON reply per line on stdout. The model is
loaded once; library logs go to stderr so stdout stays the protocol channel.

Job:  {"speaker", "text", "out", "voice_file"?, "voice_transcript"?, "language"?,
       "seed"?, "split"? (default true), "gap_ms"? (default 100)}
Reply: {"ok": true, "out", "seconds", "infer_s"} or {"ok": false, "error"}
"""

import json
import os
import random
import sys
import time
import traceback

proto = sys.stdout
sys.stdout = sys.stderr  # library prints must not corrupt the protocol

import numpy as np
import soundfile as sf
from neutts import NeuTTSMini
from sentences import split_sentences

BASE = os.path.dirname(os.path.abspath(__file__))


def load_voices():
    path = os.path.join(BASE, "voices.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def reply(obj):
    proto.write(json.dumps(obj) + "\n")
    proto.flush()


def main():
    tts = NeuTTSMini()
    voices = load_voices()
    registered = {}  # speaker -> (voice file, transcript)

    reply({"ready": True})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = json.loads(line)
        if job.get("cmd") == "stop":
            break
        try:
            speaker = job["speaker"]
            if job.get("voice_file"):
                source = (job["voice_file"], job.get("voice_transcript"), job.get("language"))
            elif speaker in voices:
                v = voices[speaker]
                source = (os.path.join(BASE, v["file"]), v["transcript"], v.get("language"))
            else:
                source = None
            if source and registered.get(speaker) != source:
                tts.add_voice(speaker, source[0], source[1], language=source[2])
                registered[speaker] = source

            # One seed per job keeps every sentence in the same voice; the
            # package has no public per-call seed, so set the private field.
            tts._seed = job.get("seed") or random.randint(0, 2**32 - 1)

            if job.get("split", True):
                sentences = split_sentences(job["text"])
            else:
                sentences = [job["text"]]
            gap = np.zeros(int(tts.sample_rate * job.get("gap_ms", 100) / 1000), dtype=np.float32)

            parts = []
            t0 = time.perf_counter()
            stream_parts = bool(job.get("stream_parts"))
            for k, sentence in enumerate(sentences):
                chunk = np.asarray(tts.infer(sentence, speaker=speaker), dtype=np.float32)
                if k and len(gap):
                    chunk = np.concatenate([gap, chunk])
                if stream_parts:
                    path = os.path.join(job["part_dir"], f"part_{k:03d}.wav")
                    sf.write(path, chunk, tts.sample_rate)
                    reply({
                        "ok": True, "part": k, "n_parts": len(sentences),
                        "out": path, "seconds": len(chunk) / tts.sample_rate,
                    })
                else:
                    parts.append(chunk)
            infer_s = time.perf_counter() - t0

            if stream_parts:
                reply({"ok": True, "done": True, "n_parts": len(sentences), "infer_s": infer_s})
            else:
                wav = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
                sf.write(job["out"], wav, tts.sample_rate)
                reply({"ok": True, "out": job["out"], "seconds": len(wav) / tts.sample_rate, "infer_s": infer_s})
        except Exception as e:  # keep the worker alive
            traceback.print_exc(file=sys.stderr)
            reply({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
