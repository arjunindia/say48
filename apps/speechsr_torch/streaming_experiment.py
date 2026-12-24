"""Measure how much context the overlap-save SpeechSR streamer really needs.

Compares chunked streaming output against full-utterance inference and reports
SNR / max error / RTF for each window configuration.

Run with the torch venv:
    ..\\.venv\\Scripts\\python.exe streaming_experiment.py [--input path.wav]
"""

import argparse
import logging
import time

logging.disable(logging.DEBUG)

import librosa
import numpy as np
import torch

from streaming_speechsr import StreamingSpeechSR, load_speechsr, MODEL_SR, OUTPUT_SR

DEFAULT_INPUT = r"C:\Users\arjun\Downloads\upv.wav"


def snr_db(ref, est):
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    err = ref - est
    return 10 * np.log10(np.sum(ref ** 2) / max(np.sum(err ** 2), 1e-12)), float(np.max(np.abs(err)))


def run_stream(model, wav, input_sr, core_ms, left_ms, right_ms, chunk_ms=20):
    sr = StreamingSpeechSR(model, input_sr=input_sr, core_ms=core_ms, left_ms=left_ms, right_ms=right_ms)
    chunk = int(input_sr * chunk_ms / 1000)
    out, first_at = [], None
    t0 = time.perf_counter()
    for i in range(0, len(wav), chunk):
        y = sr.process(wav[i:i + chunk])
        if len(y) and first_at is None:
            first_at = (i + chunk) / input_sr
        out.append(y)
    out.append(sr.flush())
    dt = time.perf_counter() - t0
    return np.concatenate(out), dt, first_at


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    torch.set_num_threads(8)
    model = load_speechsr(device="cpu")

    wav48, _ = librosa.load(args.input, sr=OUTPUT_SR, mono=True)
    wav48 = wav48[: int(args.seconds * OUTPUT_SR)].astype(np.float32)
    wav48 /= np.max(np.abs(wav48)) + 1e-8
    wav16 = librosa.resample(wav48, orig_sr=OUTPUT_SR, target_sr=MODEL_SR).astype(np.float32)
    duration = len(wav16) / MODEL_SR

    with torch.inference_mode():
        ref48 = model(torch.from_numpy(wav16).view(1, 1, -1)).squeeze().numpy()

    print(f"input: {args.input}  ({duration:.2f} s at {MODEL_SR} Hz)\n")

    configs = [
        ("context  2 ms", 80, 2, 2),
        ("context  5 ms", 80, 5, 5),
        ("context 10 ms", 80, 10, 10),
        ("context 20 ms", 80, 20, 20),
        ("core 40 ms", 40, 20, 20),
        ("core 160 ms", 160, 20, 20),
    ]

    print("A) 16 kHz input (isolates the windowing)")
    print(f"{'config':<16}{'core/left/right':>16}{'SNR (dB)':>10}{'max err':>10}{'RTF':>8}{'speed':>8}{'1st out':>9}")
    for name, core, left, right in configs:
        est, dt, first_at = run_stream(model, wav16, MODEL_SR, core, left, right)
        s, mx = snr_db(ref48, est)
        print(f"{name:<16}{f'{core}/{left}/{right} ms':>16}{s:>10.2f}{mx:>10.4f}{dt / duration:>8.3f}"
              f"{duration / dt:>7.1f}x{(first_at or 0) * 1000:>8.0f}ms")

    # B) the real pipeline: 24 kHz TTS output -> stateful resample -> SpeechSR
    print("\nB) 24 kHz input (TTS output; includes the stateful resampler)")
    import soxr

    wav24 = librosa.resample(wav48, orig_sr=OUTPUT_SR, target_sr=24000).astype(np.float32)
    wav16_ref = soxr.resample(wav24, 24000, MODEL_SR, quality="HQ").astype(np.float32)
    with torch.inference_mode():
        ref48_b = model(torch.from_numpy(wav16_ref).view(1, 1, -1)).squeeze().numpy()

    print(f"{'config':<16}{'core/left/right':>16}{'SNR (dB)':>10}{'max err':>10}{'RTF':>8}{'speed':>8}{'1st out':>9}")
    dur_b = len(wav24) / 24000
    best = None
    for name, core, left, right in [("context 10 ms", 80, 10, 10), ("context 20 ms", 80, 20, 20)]:
        est, dt, first_at = run_stream(model, wav24, 24000, core, left, right)
        s, mx = snr_db(ref48_b, est)
        print(f"{name:<16}{f'{core}/{left}/{right} ms':>16}{s:>10.2f}{mx:>10.4f}{dt / dur_b:>8.3f}"
              f"{dur_b / dt:>7.1f}x{(first_at or 0) * 1000:>8.0f}ms")
        best = est

    import soundfile as sf

    sf.write("SR_results/streaming_test_48k.wav", best, OUTPUT_SR)
    print("\nsaved SR_results/streaming_test_48k.wav")


if __name__ == "__main__":
    main()
