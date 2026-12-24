"""Minimal SpeechSR-48k (HierSpeech++) runner: any input rate -> 16 kHz -> 48 kHz.

Only the SpeechSR-48k generator is used (no TTS / TTV / style encoder).
Adapted from HierSpeechpp/inference_speechsr.py, with CPU support and timing.

Usage (from this folder):
    ..\\.venv\\Scripts\\python.exe run_speechsr.py --input_speech path\\to\\audio.wav
"""

import argparse
import os
import time

import torch
import torchaudio
from scipy.io.wavfile import write

import utils
from speechsr48k.speechsr import SynthesizerTrn as SpeechSR48

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_speech", default=r"C:\Users\arjun\Downloads\neutts_mini_1.wav")
    parser.add_argument("--output_dir", default="SR_results")
    parser.add_argument("--output_path", default=None, help="explicit output wav path")
    parser.add_argument("--ckpt_sr48", default=os.path.join(BASE, "speechsr48k", "G_100000.pth"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    h_sr48 = utils.get_hparams_from_file(
        os.path.join(os.path.split(args.ckpt_sr48)[0], "config.json")
    )
    speechsr = SpeechSR48(
        h_sr48.data.n_mel_channels,
        h_sr48.train.segment_size // h_sr48.data.hop_length,
        **h_sr48.model,
    ).to(device)
    utils.load_checkpoint(args.ckpt_sr48, speechsr, None)
    speechsr.eval()

    os.makedirs(args.output_dir, exist_ok=True)

    audio, sample_rate = torchaudio.load(args.input_speech)
    audio = audio[:1, :]  # mono
    if sample_rate != 16000:
        audio = torchaudio.functional.resample(
            audio, sample_rate, 16000, resampling_method="kaiser_window"
        )
    dur_in = audio.shape[-1] / 16000

    x = audio.unsqueeze(1).to(device)
    with torch.no_grad():
        t0 = time.perf_counter()
        y = speechsr(x)
        dt = time.perf_counter() - t0

    y = y.squeeze()
    y = y / torch.abs(y).max() * 0.999
    y = (y.cpu().numpy() * 32767).astype("int16")

    if args.output_path:
        out_path = args.output_path
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    else:
        out_path = os.path.join(
            args.output_dir, os.path.splitext(os.path.basename(args.input_speech))[0] + "_48k.wav"
        )
    write(out_path, 48000, y)

    dur_out = len(y) / 48000
    print(f"device       : {device}")
    print(f"input        : {dur_in:.3f} s @ 16 kHz")
    print(f"output       : {dur_out:.3f} s @ 48 kHz")
    print(f"inference    : {dt:.3f} s")
    print(f"RTF          : {dt / dur_out:.4f}")
    print(f"speed        : {dur_out / dt:.1f}x realtime")
    print(f"saved        : {out_path}")


if __name__ == "__main__":
    main()
