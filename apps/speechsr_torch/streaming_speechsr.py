"""Overlap-save (context-windowed) streaming inference for SpeechSR-48k.

SpeechSR's generator is non-causal but has a small finite receptive field, so a
window with enough left/right context reproduces the full-utterance result in
its centre. We process windows and emit only the central "core", discarding the
unreliable edges (no crossfading, no architecture changes).

Input resampling (e.g. 24 kHz TTS output -> the checkpoint's 16 kHz) is done
with a *stateful* soxr stream so filter state and phase carry across chunks.

The checkpoint maps 16 kHz -> 48 kHz (3x). Alignment note: with
F.interpolate(..., mode='linear', align_corners=False) the window's output index
j corresponds exactly to full-utterance output index 3*s + j for a window
starting at input sample s, so the crop is exactly [3*left, 3*(left+core)].
"""

import os

import numpy as np
import torch

import utils
from speechsr48k.speechsr import SynthesizerTrn as SpeechSR48

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_SR = 16000  # input rate the checkpoint was trained on
OUTPUT_SR = 48000  # 3x expansion


def load_speechsr(ckpt_path=None, device="cpu"):
    if ckpt_path is None:
        ckpt_path = os.path.join(BASE, "speechsr48k", "G_100000.pth")
    h = utils.get_hparams_from_file(os.path.join(os.path.dirname(ckpt_path), "config.json"))
    model = SpeechSR48(
        h.data.n_mel_channels, h.train.segment_size // h.data.hop_length, **h.model
    ).to(device)
    utils.load_checkpoint(ckpt_path, model, None)
    return model.eval()


class StreamingSpeechSR:
    """Chunked SpeechSR-48k with bounded lookahead.

    process(chunk) -> stable 48 kHz samples (possibly empty)
    flush()        -> the remaining 48 kHz samples
    """

    def __init__(
        self,
        model,
        input_sr=24000,
        core_ms=80,
        left_ms=5,  # 2 ms already matches full-utterance output (see streaming_experiment.py)
        right_ms=5,
        device="cpu",
        resample_quality="HQ",
    ):
        self.model = model.eval().to(device)
        self.device = torch.device(device)
        self.input_sr = input_sr
        self.scale = OUTPUT_SR // MODEL_SR

        def ms(v):
            return max(1, int(round(MODEL_SR * v / 1000.0)))

        self.core = ms(core_ms)
        self.left = ms(left_ms)
        self.right = ms(right_ms)

        self._resampler = None
        if input_sr != MODEL_SR:
            import soxr

            self._resampler = soxr.ResampleStream(
                input_sr, MODEL_SR, 1, dtype="float32", quality=resample_quality
            )

        self.history = np.empty(0, dtype=np.float32)  # kept for left context
        self.pending = np.empty(0, dtype=np.float32)  # model-rate, not yet emitted
        self.n_in = 0
        self.n_out = 0

    # -- public API ---------------------------------------------------------
    def process(self, chunk):
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        return self._push(self._resample(x, last=False))

    def flush(self):
        out = [self._push(self._resample(np.empty(0, dtype=np.float32), last=True))]
        while len(self.pending) > 0:
            out.append(self._run_window(min(self.core, len(self.pending))))
        out = [o for o in out if len(o)]
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)

    # -- internals ----------------------------------------------------------
    def _resample(self, x, last):
        if self._resampler is None:
            return x
        y = self._resampler.resample_chunk(x.reshape(-1, 1), last=last)
        return np.asarray(y, dtype=np.float32).reshape(-1)

    def _push(self, x):
        self.pending = np.concatenate([self.pending, x])
        out = []
        while len(self.pending) >= self.core + self.right:
            out.append(self._run_window(self.core))
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)

    def _run_window(self, n):
        left = self.history[-self.left:] if self.left > 0 else self.history[:0]
        right = self.pending[n:n + self.right]
        window = np.concatenate([left, self.pending[:n], right])

        with torch.inference_mode():
            x = torch.from_numpy(window).view(1, 1, -1).to(self.device)
            y = self.model(x).squeeze().cpu().numpy()

        out = y[self.scale * len(left): self.scale * (len(left) + n)]

        if self.left > 0:
            self.history = np.concatenate([self.history, self.pending[:n]])[-self.left:]
        self.pending = self.pending[n:]
        self.n_in += n
        self.n_out += len(out)
        return out
