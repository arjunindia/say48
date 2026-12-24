"""Export the SpeechSR-48k generator weights for the C port.

Resolves weight_norm, then writes a flat float32 file plus a text manifest:

    weights.bin   all tensors, concatenated
    weights.txt   one line per tensor: name offset dim0 [dim1 [dim2]]

Usage (torch venv):
    .venv\\Scripts\\python.exe tools\\export_speechsr.py
"""

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR_DIR = os.path.join(ROOT, "apps", "speechsr_torch")
sys.path.insert(0, SR_DIR)

import utils  # noqa: E402
from speechsr48k.speechsr import SynthesizerTrn  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=os.path.join(SR_DIR, "speechsr48k", "G_100000.pth"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "native", "weights"))
    args = parser.parse_args()

    h = utils.get_hparams_from_file(os.path.join(os.path.dirname(args.ckpt), "config.json"))
    model = SynthesizerTrn(
        h.data.n_mel_channels, h.train.segment_size // h.data.hop_length, **h.model
    )
    utils.load_checkpoint(args.ckpt, model, None)
    model.dec.remove_weight_norm()  # folds weight_g/weight_v into weight
    for mod in model.dec.modules():  # conv_pre is not covered by the method above
        if hasattr(mod, "weight_g"):
            torch.nn.utils.remove_weight_norm(mod)
    model.eval()

    tensors = {}
    for name, p in model.dec.named_parameters():
        tensors[name] = p.detach().float().cpu().numpy()
    for name, b in model.dec.named_buffers():
        tensors[name] = b.detach().float().cpu().numpy()

    os.makedirs(args.out_dir, exist_ok=True)
    bin_path = os.path.join(args.out_dir, "speechsr_f32.bin")
    txt_path = os.path.join(args.out_dir, "speechsr_f32.txt")

    offset = 0
    lines = []
    with open(bin_path, "wb") as f:
        for name, arr in tensors.items():
            arr = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
            f.write(arr.tobytes())
            dims = " ".join(str(d) for d in tensors[name].shape)
            lines.append(f"{name} {offset} {dims}")
            offset += arr.size

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Mirror into the Python package so wheels ship with the weights.
    pkg_weights = os.path.join(ROOT, "src", "say48", "weights")
    os.makedirs(pkg_weights, exist_ok=True)
    for src in (bin_path, txt_path):
        with open(src, "rb") as fsrc, open(os.path.join(pkg_weights, os.path.basename(src)), "wb") as fdst:
            fdst.write(fsrc.read())

    n_params = sum(a.size for a in tensors.values())
    print(f"exported {len(tensors)} tensors, {n_params} values -> {bin_path} ({os.path.getsize(bin_path) / 2**20:.2f} MB)")
    print(f"manifest: {txt_path} (mirrored to {pkg_weights})")


if __name__ == "__main__":
    main()
