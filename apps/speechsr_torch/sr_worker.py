"""Long-lived SpeechSR-48k worker for say48d.

JSON lines on stdin -> JSON lines on stdout. The model is loaded once; logs go
to stderr so stdout stays the protocol channel.

Session protocol (one session at a time, enforced by the daemon):
    {"cmd": "sr_start", "out": path, "play": bool}
    {"cmd": "sr_part", "in": path}   # 24 kHz wav; replies with the stable output length
    {"cmd": "sr_end"}               # writes out (and plays if asked); replies with totals
Single shot:
    {"cmd": "sr", "in": path, "out": path, "play": bool}
"""

import json
import logging
import sys
import time
import traceback

proto = sys.stdout
sys.stdout = sys.stderr

logging.disable(logging.DEBUG)

import numpy as np
import soundfile as sf

IN_SR = 24000  # what the TTS stage writes
OUTPUT_SR = 48000

_model = None
_torch_model = None


def new_streamer():
    """Native extension (say48 package) when available, torch otherwise."""
    global _model, _torch_model
    try:
        try:
            import say48
        except ImportError:
            import os

            src = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "src",
            )
            sys.path.insert(0, src)
            import say48

        if _model is None:
            _model = say48.SpeechSR()
            print("[sr] backend: native (say48._sr)", flush=True)
        return say48.StreamingSpeechSR(
            model=_model, input_sr=IN_SR, core_ms=80, left_ms=5, right_ms=5
        )
    except Exception as e:
        import torch
        from streaming_speechsr import StreamingSpeechSR, load_speechsr

        if _torch_model is None:
            print(f"[sr] backend: torch ({e})", flush=True)
            torch.set_num_threads(8)
            _torch_model = load_speechsr(device="cpu")
        return StreamingSpeechSR(_torch_model, input_sr=IN_SR, core_ms=80, left_ms=5, right_ms=5)


def reply(obj):
    proto.write(json.dumps(obj) + "\n")
    proto.flush()


def load_mono(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != IN_SR:
        import librosa

        x = librosa.resample(x, orig_sr=sr, target_sr=IN_SR).astype(np.float32)
    return x


def main():
    session = None

    def start(job):
        nonlocal session
        stream = None
        if job.get("play"):
            import sounddevice as sd

            stream = sd.OutputStream(
                samplerate=OUTPUT_SR, channels=1, dtype="float32", latency="low"
            )
            stream.start()
        session = {
            "streamer": new_streamer(),
            "chunks": [],
            "out": job["out"],
            "stream": stream,
            "infer_s": 0.0,
            "t_start": time.perf_counter(),
            "first_emit_s": None,
        }
        reply({"ok": True})

    def part(job):
        x = load_mono(job["in"])
        t0 = time.perf_counter()
        # feed in small slices so playback starts as soon as the streamer emits
        slice_len = int(IN_SR * 0.02)
        for i in range(0, len(x), slice_len):
            y = session["streamer"].process(x[i:i + slice_len])
            if len(y):
                if session["first_emit_s"] is None:
                    session["first_emit_s"] = time.perf_counter() - session["t_start"]
                session["chunks"].append(y)
                if session["stream"] is not None:
                    session["stream"].write(np.ascontiguousarray(y, dtype=np.float32).reshape(-1, 1))
        session["infer_s"] += time.perf_counter() - t0
        reply({"ok": True, "seconds": len(x) / IN_SR})

    def end():
        nonlocal session
        y = session["streamer"].flush()
        if len(y):
            session["chunks"].append(y)
            if session["stream"] is not None:
                session["stream"].write(np.ascontiguousarray(y, dtype=np.float32).reshape(-1, 1))

        total = np.concatenate(session["chunks"]) if session["chunks"] else np.zeros(0, np.float32)
        if session["stream"] is not None:
            session["stream"].stop()
            session["stream"].close()
        elif len(total):
            total = (total / np.max(np.abs(total)) * 0.999).astype(np.float32)

        sf.write(session["out"], total, OUTPUT_SR)
        reply({
            "ok": True, "out": session["out"],
            "seconds": len(total) / OUTPUT_SR, "infer_s": session["infer_s"],
            "first_emit_s": session["first_emit_s"],
        })
        session = None

    reply({"ready": True})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = json.loads(line)
        cmd = job.get("cmd")
        if cmd == "stop":
            break
        try:
            if cmd == "sr_start":
                start(job)
            elif cmd == "sr_part":
                part(job)
            elif cmd == "sr_end":
                end()
            elif cmd == "sr":
                start(job)
                part(job)
                end()
            else:
                reply({"ok": False, "error": f"unknown command {cmd!r}"})
        except Exception as e:  # keep the worker alive
            traceback.print_exc(file=sys.stderr)
            reply({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
