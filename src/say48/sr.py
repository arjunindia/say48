"""Python wrapper around the native SpeechSR-48k extension.

SpeechSR super-resolves 16 kHz mono speech to 48 kHz (HierSpeech++ generator,
ported to C with AVX2/OpenMP kernels; ~2.7x faster than the PyTorch original
at a fraction of the memory).

    import numpy as np
    from say48 import SpeechSR, StreamingSpeechSR

    sr = SpeechSR()
    y48 = sr.forward(x16)                       # float32, [3*n]

    stream = StreamingSpeechSR(input_sr=24000)  # e.g. NeuTTS output
    out = stream.process(chunk24)               # stable 48 kHz samples
    tail = stream.flush()

Threading: the C engine releases the GIL during ``sr_forward``, and each
``SpeechSR`` instance serializes its own calls with a lock (its native
scratch buffers are per-model state). One instance may be shared by many
threads; separate instances run truly in parallel. ``StreamingSpeechSR``
is stateful — use one streamer per task/thread (it may share one
``SpeechSR``).
"""

import threading
from pathlib import Path

import numpy as np

from ._sr import NativeModel

__all__ = ["SpeechSR", "StreamingSpeechSR"]
__version__ = "0.1.2"

MODEL_SR = 16000
OUTPUT_SR = 48000

_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_BIN = str(_WEIGHTS_DIR / "speechsr_f32.bin")
DEFAULT_TXT = str(_WEIGHTS_DIR / "speechsr_f32.txt")


class SpeechSR:
    """16 kHz -> 48 kHz speech super-resolution (one-shot and windowed)."""

    def __init__(self, weights_bin=None, weights_txt=None, core=4096, ctx=512, threads=None):
        self._lock = threading.Lock()
        self._model = NativeModel(weights_bin or DEFAULT_BIN, weights_txt or DEFAULT_TXT)
        if core is not None:
            self._model.set_window(int(core), int(ctx))
        if threads:
            self._model.set_threads(int(threads))

    @staticmethod
    def _checked(x):
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"expected a 1-D signal, got shape {arr.shape}")
        return np.ascontiguousarray(arr)

    def forward(self, x):
        """Super-resolve a 1-D float32 signal. Returns a new float32 array of 3*len(x).

        Thread-safe: calls on this instance are serialized, but the native
        call releases the GIL, so other threads/instances proceed in parallel.
        """
        arr = self._checked(x)
        out = np.empty(3 * len(arr), dtype=np.float32)
        if len(arr):
            with self._lock:
                self._model.forward_into(arr, out)
        return out

    __call__ = forward

    def forward_into(self, x, out):
        """Super-resolve into a preallocated float32 output buffer (zero-allocation)."""
        dst = np.asarray(out, dtype=np.float32)
        if dst.ndim != 1:
            raise ValueError(f"expected a 1-D output buffer, got shape {dst.shape}")
        with self._lock:
            self._model.forward_into(self._checked(x), dst)
        return out

    def set_window(self, core, ctx):
        """core samples per window, ctx of context per side (0 = whole input)."""
        with self._lock:
            self._model.set_window(int(core), int(ctx))

    def set_threads(self, n):
        with self._lock:
            self._model.set_threads(int(n))

    def close(self):
        with self._lock:
            self._model.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class StreamingSpeechSR:
    """Overlap-save streaming super-resolution.

    Feed arbitrary-rate chunks in, get stable 48 kHz samples out. Input is
    resampled to 16 kHz with a stateful soxr stream (filter state and phase
    carry across chunks), then windowed: each inference window emits only its
    central core, discarding the unreliable edges.
    """

    def __init__(self, model=None, input_sr=24000, core_ms=80, left_ms=5, right_ms=5):
        self.model = model or SpeechSR()
        # Single-window forwards: windowing is this class's job.
        self.model.set_window(0, 0)
        self.input_sr = input_sr
        self.scale = OUTPUT_SR // MODEL_SR
        self.core = max(1, int(round(MODEL_SR * core_ms / 1000)))
        self.left = max(1, int(round(MODEL_SR * left_ms / 1000)))
        self.right = max(1, int(round(MODEL_SR * right_ms / 1000)))

        self._resampler = None
        if input_sr != MODEL_SR:
            import soxr

            self._resampler = soxr.ResampleStream(
                input_sr, MODEL_SR, 1, dtype="float32", quality="HQ"
            )

        self.history = np.empty(0, dtype=np.float32)
        self.pending = np.empty(0, dtype=np.float32)

    def _resample(self, x, last):
        if self._resampler is None:
            return np.asarray(x, dtype=np.float32).reshape(-1)
        y = self._resampler.resample_chunk(
            np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 1), last=last
        )
        return np.asarray(y, dtype=np.float32).reshape(-1)

    def process(self, chunk):
        """Feed input-rate samples; returns the stable 48 kHz samples (maybe empty)."""
        self.pending = np.concatenate([self.pending, self._resample(chunk, last=False)])
        out = []
        while len(self.pending) >= self.core + self.right:
            out.append(self._run_window(self.core))
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)

    def flush(self):
        """Drain the tail after the last chunk."""
        eof = self._resample(np.empty(0, np.float32), last=True)
        self.pending = np.concatenate([self.pending, eof])
        out = []
        while len(self.pending):
            out.append(self._run_window(min(self.core, len(self.pending))))
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)

    def _run_window(self, n):
        left = self.history[-self.left:]
        right = self.pending[n:n + self.right]
        window = np.concatenate([left, self.pending[:n], right])
        y = self.model.forward(window)
        out = y[self.scale * len(left):self.scale * (len(left) + n)]
        self.history = np.concatenate([self.history, self.pending[:n]])[-self.left:]
        self.pending = self.pending[n:]
        return out
