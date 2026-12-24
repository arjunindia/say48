"""CPU benchmark for a FastWave checkpoint on a given wav file.

Reproduces the repo's streaming pipeline (band mask + band-limited low-quality
condition, see streaming_inference.py) and reports RTF / speed (x realtime).

Usage:
    .venv\\Scripts\\python.exe bench_fastwave.py
"""

import time

import hydra
import librosa
import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf
from scipy.signal import resample_poly

from src.trainer.inferencer import edm_sampler

CKPT = r"C:\Users\arjun\Downloads\checkpoint-epoch140.pth"
WAV = r"C:\Users\arjun\Downloads\neutts_mini_1.wav"
OUT_SR = 48000
INPUT_SR = 24000  # the test file is 24 kHz mono
FFT_SIZE = 1024 // 2 + 1
CHUNK = 32768  # config.audio.length, 0.683 s @ 48 kHz
STEPS = 8
RHO = 8
REPS = 3


def resample_exact(wav, orig_sr, target_sr, target_len=None):
    if orig_sr == target_sr:
        out = wav.astype(np.float32, copy=False)
    else:
        out = resample_poly(wav, target_sr, orig_sr).astype(np.float32)
    if target_len is not None:
        if len(out) > target_len:
            out = out[:target_len]
        elif len(out) < target_len:
            out = np.pad(out, (0, target_len - len(out)))
    return out


def load_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = hydra.utils.instantiate(OmegaConf.create(ck["config"]["model"]))
    model.load_state_dict(ck["state_dict"], strict=True)  # raises if arch mismatch
    return model.eval()


def run_full(model, wav_l, band, steps):
    """wav_l: 1-D tensor. Returns (1-D output, seconds)."""
    wav_l = wav_l.unsqueeze(0)
    noise = torch.randn_like(wav_l)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = edm_sampler(
            net=model, x_init=noise, wav_l=wav_l, band=band,
            num_steps=steps, rho=RHO, guidance=1.0,
        )
    return out.squeeze(0), time.perf_counter() - t0


def run_streaming(model, wav_l, band, steps, chunk, overlap):
    hop = chunk // 2 if overlap else chunk
    n_chunks = max(1, int(np.ceil((len(wav_l) - chunk) / hop)) + 1)
    padded = torch.nn.functional.pad(wav_l, (0, max(0, (n_chunks - 1) * hop + chunk - len(wav_l))))
    chunks = [padded[i * hop:i * hop + chunk] for i in range(n_chunks)]

    outs, proc = [], 0.0
    for c in chunks:
        out, dt = run_full(model, c, band, steps)
        proc += dt
        outs.append(out)

    if overlap:
        window = torch.hann_window(chunk)
        ola = torch.zeros(len(padded))
        wsum = torch.zeros(len(padded))
        for i, o in enumerate(outs):
            ola[i * hop:i * hop + chunk] += o * window
            wsum[i * hop:i * hop + chunk] += window
        recon = ola / wsum.clamp_min(1e-8)
    else:
        recon = torch.cat(outs)
    return recon[:len(wav_l)], proc, n_chunks


def bench(fn, *args):
    fn(*args)  # warmup
    times = [fn(*args)[1] for _ in range(REPS)]
    return float(np.mean(times)), float(np.min(times))


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(8)

    model = load_model()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: EDMPrecond  params={n_params:,}  threads={torch.get_num_threads()}")

    wav_hr, _ = librosa.load(WAV, sr=OUT_SR, mono=True)
    wav_hr = wav_hr / (np.max(np.abs(wav_hr)) + 1e-8)
    wav_l_np = resample_exact(
        resample_exact(wav_hr, OUT_SR, INPUT_SR), INPUT_SR, OUT_SR, target_len=len(wav_hr)
    )
    wav_l = torch.from_numpy(wav_l_np).float()

    cutoff = int(round(min(INPUT_SR / OUT_SR, 1.0) * FFT_SIZE))
    band = torch.zeros(FFT_SIZE, dtype=torch.int64)
    band[:cutoff] = 1
    band = band.unsqueeze(0)

    duration = len(wav_hr) / OUT_SR
    print(f"Audio: {duration:.3f} s @ {OUT_SR} Hz ({len(wav_hr)} samples), input cond {INPUT_SR} Hz, band cutoff bin {cutoff}")

    rows = []
    for steps in (4, STEPS):
        mean_s, min_s = bench(run_full, model, wav_l, band, steps)
        rows.append((f"full-file, {steps} NFE", 1, mean_s, min_s))

        mean_s, min_s = bench(run_streaming, model, wav_l, band, steps, CHUNK, True)
        _, _, n_chunks = run_streaming(model, wav_l, band, steps, CHUNK, True)
        rows.append((f"streaming 50% OL, {steps} NFE", n_chunks, mean_s, min_s))

    print()
    print(f"{'mode':<28}{'chunks':>7}{'time mean (s)':>15}{'time min (s)':>13}{'RTF mean':>10}{'RTF min':>9}{'speed x':>9}")
    for name, n_chunks, mean_s, min_s in rows:
        print(f"{name:<28}{n_chunks:>7}{mean_s:>15.3f}{min_s:>13.3f}{mean_s / duration:>10.3f}{min_s / duration:>9.3f}{duration / mean_s:>9.1f}")

    # Save one reconstruction for listening (8 NFE, streaming 50% overlap)
    with torch.inference_mode():
        recon, proc, _ = run_streaming(model, wav_l, band, STEPS, CHUNK, True)
    out_path = "fastwave_out_48k.wav"
    sf.write(out_path, recon.numpy(), OUT_SR)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
