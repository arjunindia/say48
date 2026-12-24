"""Per-stage parity between the torch SpeechSR-48k and the C port (native/).

Runs the C binary in single-window mode with stage dumps, rebuilds the same
stages in torch, and compares each one (SNR, max abs error).

Usage (torch venv):
    .venv\\Scripts\\python.exe tools\\parity_speechsr.py [test16k.wav]
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR_DIR = os.path.join(ROOT, "apps", "speechsr_torch")
sys.path.insert(0, SR_DIR)

import utils  # noqa: E402
from speechsr48k.speechsr import SynthesizerTrn  # noqa: E402

EXE = os.path.join(ROOT, "native", "build", "Release", "sr_native.exe")
WEIGHTS = os.path.join(ROOT, "native", "weights", "speechsr_f32.bin")


def snr(a, b):
    e = a - b
    return 10 * np.log10(np.sum(a.astype(np.float64) ** 2) / max(np.sum(e.astype(np.float64) ** 2), 1e-30))


def load_model():
    ckpt = os.path.join(SR_DIR, "speechsr48k", "G_100000.pth")
    h = utils.get_hparams_from_file(os.path.join(os.path.dirname(ckpt), "config.json"))
    model = SynthesizerTrn(h.data.n_mel_channels, h.train.segment_size // h.data.hop_length, **h.model)
    utils.load_checkpoint(ckpt, model, None)
    return model.eval()


def torch_stages(model, wav16):
    dec = model.dec
    with torch.no_grad():
        x = torch.from_numpy(wav16).view(1, 1, -1)
        pre = dec.conv_pre(x)
        interp = F.interpolate(pre, int(pre.shape[-1] * 3), mode="linear")
        res = [blk(interp) for blk in dec.resblocks]
        mean = sum(res) / len(res)
        post_act = dec.activation_post(mean)
        post_conv = dec.conv_post(post_act)
        out = torch.tanh(post_conv)
    stages = {"pre": pre[0], "interp": interp[0], "post_act": post_act[0], "post_conv": post_conv[0], "out": out[0]}
    for i, r in enumerate(res):
        stages[f"res{i}"] = r[0]
    return stages


def main():
    wav_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "tests", "fixtures", "test16k.wav")
    wav16, sr = sf.read(wav_path, dtype="float32")
    if sr != 16000:
        raise SystemExit(f"{wav_path} must be 16 kHz, got {sr}")

    model = load_model()
    ref = torch_stages(model, wav16)

    with tempfile.TemporaryDirectory() as dump:
        out_wav = os.path.join(dump, "out_c.wav")
        subprocess.run(
            [EXE, "-i", wav_path, "-o", out_wav, "-w", WEIGHTS, "--core", "0", "--dump", dump],
            check=True,
        )
        index = os.path.join(dump, "index.txt")
        print(f"{'stage':<10}{'shape':>16}{'SNR (dB)':>12}{'max err':>12}")
        worst = float("inf")
        with open(index) as f:
            for line in f:
                fname, rows, cols = line.split()
                key = fname.split("_", 1)[1].rsplit(".", 1)[0]
                c = np.fromfile(os.path.join(dump, fname), dtype=np.float32).reshape(int(rows), int(cols))
                t = ref[key].numpy()
                if c.shape != t.shape:
                    print(f"{key:<10}{str(c.shape):>16} vs torch {t.shape}  SHAPE MISMATCH")
                    worst = -1
                    continue
                s = snr(t, c)
                worst = min(worst, s)
                print(f"{key:<10}{str(c.shape):>16}{s:>12.2f}{np.max(np.abs(t - c)):>12.2e}")

    print(f"\nworst stage SNR: {worst:.2f} dB")
    if worst < 60:
        raise SystemExit("parity FAILED (worst stage < 60 dB)")


if __name__ == "__main__":
    main()
