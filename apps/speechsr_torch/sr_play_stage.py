"""Read raw float32 24 kHz audio from stdin, super-resolve it to 48 kHz with the
overlap-save streamer, and play it through the speakers as it arrives.

Optionally saves what was played with --save.

Run with the torch venv:
    ..\\.venv\\Scripts\\python.exe sr_play_stage.py [--save out.wav]
"""

import argparse
import logging
import sys
import time

logging.disable(logging.DEBUG)

import numpy as np
import soundfile as sf
import torch

from streaming_speechsr import StreamingSpeechSR, load_speechsr

INPUT_SR = 24000
OUTPUT_SR = 48000
CHUNK_MS = 20


def read_exact(stream, nbytes):
    buf = bytearray()
    while len(buf) < nbytes:
        part = stream.read(nbytes - len(buf))
        if not part:
            break
        buf.extend(part)
    return bytes(buf)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-ms", type=float, default=80)
    parser.add_argument("--left-ms", type=float, default=5)
    parser.add_argument("--right-ms", type=float, default=5)
    parser.add_argument("--save", default=None, help="also write the played audio to this wav")
    parser.add_argument("--device", default=None, help="output device (see sounddevice.query_devices)")
    parser.add_argument("--latency", default="low")
    parser.add_argument("--ckpt", default=None, help="SpeechSR checkpoint (default: the one in speechsr48k/)")
    args = parser.parse_args()

    import sounddevice as sd

    torch.set_num_threads(8)
    model = load_speechsr(ckpt_path=args.ckpt, device="cpu")
    streamer = StreamingSpeechSR(
        model, input_sr=INPUT_SR, core_ms=args.core_ms, left_ms=args.left_ms, right_ms=args.right_ms
    )

    out = sd.OutputStream(
        samplerate=OUTPUT_SR, channels=1, dtype="float32", latency=args.latency, device=args.device
    )
    out.start()

    chunk_bytes = int(INPUT_SR * CHUNK_MS / 1000) * 4  # float32
    saved = []
    played = 0
    first_out = None
    t0 = time.perf_counter()

    def emit(y):
        nonlocal played, first_out
        if not len(y):
            return
        if first_out is None:
            first_out = time.perf_counter() - t0
        out.write(np.ascontiguousarray(y, dtype=np.float32).reshape(-1, 1))
        played += len(y)
        if args.save:
            saved.append(y.copy())

    try:
        while True:
            raw = read_exact(sys.stdin.buffer, chunk_bytes)
            if not raw:
                break
            emit(streamer.process(np.frombuffer(raw, dtype=np.float32)))
        emit(streamer.flush())
    finally:
        out.stop()
        out.close()

    wall = time.perf_counter() - t0
    if args.save and saved:
        sf.write(args.save, np.concatenate(saved), OUTPUT_SR)

    audio = played / OUTPUT_SR
    print(
        f"[sr+play] first audio after {(first_out or 0) * 1000:.0f} ms, "
        f"played {audio:.2f} s in {wall:.2f} s wall"
    )


if __name__ == "__main__":
    main()
