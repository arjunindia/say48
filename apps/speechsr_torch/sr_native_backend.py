"""ctypes binding for the native SpeechSR-48k library (numpy only, no torch).

    from sr_native_backend import NativeSR, NativeStreamingSR

    sr = NativeSR()                  # loads sr_native.dll + the weights
    y48 = sr.forward(x16)             # 16 kHz mono float32 -> 48 kHz

    stream = NativeStreamingSR()     # 24 kHz in, 48 kHz out, overlap-save
    out = stream.process(chunk24)
    tail = stream.flush()

Build the DLL with:
    cmake --build sr_native\\build --config Release --target sr_shared
"""

import ctypes
import os

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
# Legacy ctypes backend; the supported path is the say48 package (src/say48).
DEFAULT_DLL = os.path.join(BASE, "..", "..", "native", "build", "Release", "sr_native.dll")
DEFAULT_BIN = os.path.join(BASE, "..", "..", "native", "weights", "speechsr_f32.bin")
DEFAULT_TXT = os.path.join(BASE, "..", "..", "native", "weights", "speechsr_f32.txt")

MODEL_SR = 16000
OUTPUT_SR = 48000


class NativeSR:
    def __init__(self, weights_bin=DEFAULT_BIN, weights_txt=DEFAULT_TXT, dll=DEFAULT_DLL,
                 core=4096, ctx=512):
        self._lib = ctypes.CDLL(os.path.abspath(dll))
        self._lib.sr_load.restype = ctypes.c_void_p
        self._lib.sr_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self._lib.sr_free.argtypes = [ctypes.c_void_p]
        self._lib.sr_set_window.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._lib.sr_forward.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        self._m = self._lib.sr_load(os.path.abspath(weights_bin).encode(), os.path.abspath(weights_txt).encode())
        if not self._m:
            raise RuntimeError("sr_load failed (missing weights?)")
        self._lib.sr_set_window(self._m, core, ctx)

    def forward(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        out = np.empty(3 * len(x), dtype=np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        self._lib.sr_forward(
            self._m, x.ctypes.data_as(fp), ctypes.c_int(len(x)), out.ctypes.data_as(fp)
        )
        return out

    def close(self):
        if self._m:
            self._lib.sr_free(self._m)
            self._m = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class NativeStreamingSR:
    """Overlap-save streamer over NativeSR: any input rate -> 16 kHz -> 48 kHz.

    Same windowing as StreamingSpeechSR (emit only the central core).
    """

    def __init__(self, model=None, input_sr=24000, core_ms=80, left_ms=5, right_ms=5):
        self.model = model or NativeSR()
        self.input_sr = input_sr
        self.scale = OUTPUT_SR // MODEL_SR
        self.core = max(1, int(round(MODEL_SR * core_ms / 1000)))
        self.left = max(1, int(round(MODEL_SR * left_ms / 1000)))
        self.right = max(1, int(round(MODEL_SR * right_ms / 1000)))

        self._resampler = None
        if input_sr != MODEL_SR:
            import soxr

            self._resampler = soxr.ResampleStream(input_sr, MODEL_SR, 1, dtype="float32", quality="HQ")

        self.history = np.empty(0, dtype=np.float32)
        self.pending = np.empty(0, dtype=np.float32)

    def _resample(self, x, last):
        if self._resampler is None:
            return x
        y = self._resampler.resample_chunk(np.asarray(x, np.float32).reshape(-1, 1), last=last)
        return np.asarray(y, dtype=np.float32).reshape(-1)

    def process(self, chunk):
        self.pending = np.concatenate([self.pending, self._resample(chunk, last=False)])
        out = []
        while len(self.pending) >= self.core + self.right:
            out.append(self._run_window(self.core))
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)

    def flush(self):
        self.pending = np.concatenate([self.pending, self._resample(np.empty(0, np.float32), last=True)])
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
