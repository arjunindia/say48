"""say48's NeuTTS Mini 1 engine: a direct binding to the runtime C API.

The TTS half of say48 runs entirely in the vendored NeuTTS native library
(``_neutts/neutts.dll`` / ``libneutts.so`` / ``libneutts.dylib``, fetched by
``tools/fetch_neutts_runtime.py`` at build time); this module is only the
Python<->C mapping (ctypes), adapted from the ``neutts`` 2.0.0 Python layer
(``_runtime.py`` / ``neutts_mini.py``) with the Hugging Face download path
and the telemetry reporter *removed*:

- the model folder must be local (backbone + decoder GGUFs; the voice
  encoder too when cloning) — nothing is ever downloaded;
- ``options.telemetry`` is always 0, so the engine makes no network calls
  (Perth watermarking and word timings, unused by say48, are also dropped).

Threading: ``ctypes.CDLL`` releases the GIL around foreign calls, so a
 synthesis running in one thread does not block Python work in others.
Calls on one engine instance are serialized with a per-instance lock (the
native model handle is used one call at a time, as upstream), but separate
instances run fully in parallel. ``Infer_stream`` runs the native call on a
worker thread and hands chunks through a queue.

Licence: the vendored runtime is used under the NeuTTS Open License 1.0 —
see ``_neutts/NEUTTS_LICENSE.txt`` (modified files: this module and the
build-time fetch that assembles ``_neutts/``).
"""

import ctypes as C
import functools
import json
import os
import queue
import random
import sys
import tempfile
import threading
import warnings
from pathlib import Path

import numpy as np

__all__ = ["NativeMiniEngine", "resolve_models_dir"]

BACKBONE_FILE = "neutts-backbone-q8_0.gguf"
DECODER_FILE = "neutts-decoder-q8_0.gguf"
ENCODER_FILE = "neutts-voice-encoder-q8_0.gguf"  # only cloning needs it
SAMPLE_RATE = 24000

_BASE = Path(__file__).resolve().parent / "_neutts"
_DATA_DIR = _BASE / "data"
_VOICES_DIR = _BASE / "voices"

_NEURAL_ENGINE = {"background": 0, "wait": 1, "off": 2}
_CUT_SHORT = "the audio stopped at the 30 s limit before the end of the text: split the text into shorter calls"
_VOICE_WARNINGS = (
    (1, "A recording under 3 seconds clones the voice less closely; 5 to 8 seconds works best."),
    (2, "A long recording slows every request; 5 to 8 seconds is enough."),
    (4, "There may be a sound just before the first word or after the last; trimming it can help."),
    (8, "Some of this voice's word timings may be off."),
)

try:
    _VOICES = json.loads((_VOICES_DIR / "voices.json").read_text(encoding="utf-8"))
except (OSError, ValueError):
    _VOICES = {}


def _lib_filename():
    return {"darwin": "libneutts.dylib", "win32": "neutts.dll"}.get(sys.platform, "libneutts.so")


def resolve_models_dir(models_dir=None):
    """Find the local folder holding the NeuTTS GGUF files.

    Order: explicit ``models_dir`` argument, ``$SAY48_MODELS_DIR``, then a
    ``_models/`` folder shipped inside the package (none today). Raises
    ``FileNotFoundError`` with setup instructions — no download ever happens.
    """
    candidates = []
    if models_dir:
        candidates.append(("models_dir argument", Path(models_dir)))
    env = os.environ.get("SAY48_MODELS_DIR")
    if env:
        candidates.append(("SAY48_MODELS_DIR", Path(env)))
    bundled = Path(__file__).resolve().parent / "_models"
    if (bundled / BACKBONE_FILE).is_file():
        candidates.append(("bundled models", bundled))

    hint = (
        "supply the NeuTTS GGUF files locally: pass models_dir=, set "
        "SAY48_MODELS_DIR, or load an embed-mode .ttsrx bundle "
        "(say48.load_bundle(...).voice_tts())"
    )
    for label, folder in candidates:
        missing = [f for f in (BACKBONE_FILE, DECODER_FILE) if not (folder / f).is_file()]
        if not missing:
            return folder
        raise FileNotFoundError(
            f"NeuTTS model file(s) {missing} not found in the {label} folder {folder}; {hint}"
        )
    raise FileNotFoundError(f"no local NeuTTS model folder found; {hint}")


class _Options(C.Structure):
    _fields_ = [
        ("n_threads", C.c_int),
        ("data_dir", C.c_char_p),
        ("neural_engine", C.c_int),
        ("telemetry", C.c_int),  # always 0 here: no usage reporting, ever
        ("reserved", C.c_int * 4),
    ]


_AUDIO_CB = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_float), C.c_size_t, C.c_void_p)
_PTR, _STR, _OUT = C.c_void_p, C.c_char_p, C.POINTER(C.c_void_p)
_FUNCTIONS = {
    "neutts_last_error": (_STR, []),
    "neutts_options_default": (_Options, []),
    "neutts_model_open": (C.c_int, [_STR, _STR, C.POINTER(_Options), _OUT]),
    "neutts_model_close": (None, [_PTR]),
    "neutts_supports_language": (C.c_int, [_PTR, _STR]),
    "neutts_voice_open": (C.c_int, [_PTR, _STR, _STR, _STR, _OUT]),
    "neutts_voice_create_ex": (
        C.c_int,
        [_PTR, _STR, C.POINTER(C.c_float), C.c_size_t, C.c_int, _STR, _STR, _STR, C.POINTER(C.c_uint32)],
    ),
    "neutts_voice_close": (None, [_PTR]),
    "neutts_synthesize": (C.c_int, [_PTR, _PTR, _STR, _STR, C.c_uint64, _OUT]),
    "neutts_synthesize_stream": (C.c_int, [_PTR, _PTR, _STR, _STR, C.c_uint64, _AUDIO_CB, _PTR, _OUT]),
    "neutts_audio_samples": (C.POINTER(C.c_float), [_PTR, C.POINTER(C.c_size_t)]),
    "neutts_audio_cut_short": (C.c_int, [_PTR]),
    "neutts_audio_free": (None, [_PTR]),
}
_ERRORS = {1: ValueError, 2: FileNotFoundError, 5: ValueError, 6: MemoryError}  # neutts_status by number


@functools.lru_cache(maxsize=1)
def _load_library():
    """Load the vendored native library (once). ``CDLL`` (not ``PyDLL``):
    the GIL is released around foreign calls, so native synthesis in one
    thread never blocks Python threads."""
    lib_path = _BASE / _lib_filename()
    if not lib_path.is_file() or not (_DATA_DIR / "zh_g2p.bin").is_file():
        raise ImportError(
            "the vendored NeuTTS native runtime is missing from this install "
            f"(expected {_lib_filename()} and data/ under {_BASE}). Wheels built "
            "from say48 releases include it; for a source checkout run: "
            "python tools/fetch_neutts_runtime.py"
        )
    lib = C.CDLL(str(lib_path))
    for name, (result, arguments) in _FUNCTIONS.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = result, arguments
    return lib


def _check(lib, status):
    if status:
        message = lib.neutts_last_error().decode("utf-8", "replace")
        raise _ERRORS.get(status, RuntimeError)(message)


def _c_text(text):
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if "\0" in text:
        raise ValueError("text contains a NUL character")
    return text.encode("utf-8")


def _base(language):
    return language.replace("_", "-").split("-")[0].lower()


_scripts = {
    "ja": ("Japanese", ((0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F))),
    "ko": ("Korean", ((0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F))),
    "zh": ("Chinese", ((0x4E00, 0x9FFF), (0x3400, 0x4DBF))),
}


def _hinted(error, text, language):
    """Append a language hint when the text is mostly ja/ko/zh script."""
    if not isinstance(error, ValueError) or _base(language.decode()) in _scripts:
        return error
    letters = [c for c in text.decode("utf-8") if c.isalpha()]

    def script(c):
        return next((k for k, (_, ranges) in _scripts.items() if any(a <= ord(c) <= b for a, b in ranges)), None)

    found = {script(c) for c in letters} - {None}
    if not found or 2 * sum(script(c) in found for c in letters) < len(letters):
        return error
    code = next(k for k in _scripts if k in found)
    return type(error)(f'{error} (it looks {_scripts[code][0]}, but the language is "{language.decode()}": pass language="{code}")')


def _check_seed(seed):
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int or None, not {type(seed).__name__}")
    if not 0 <= int(seed) < 2**64:
        raise ValueError(f"seed must be from 0 to 2**64 - 1, not {seed}")
    return int(seed)


def _mono(audio):
    """A recording's samples (channels averaged) and its sample rate."""
    if isinstance(audio, (str, os.PathLike)):
        import soundfile

        if not os.path.exists(audio):
            raise FileNotFoundError(f"no recording at {os.fspath(audio)}")
        samples, sample_rate = soundfile.read(audio, dtype="float32", always_2d=True)
    else:
        if not isinstance(audio, (tuple, list)) or len(audio) != 2:
            raise TypeError("audio must be a file, or (samples, sample_rate)")
        samples, sample_rate = audio
        samples = np.asarray(samples)
        if not np.issubdtype(samples.dtype, np.floating):
            raise ValueError("samples must be floats between -1 and 1")
        if samples.ndim not in (1, 2) or samples.size == 0:
            raise ValueError(f"samples must be 1-D or 2-D, and not empty: not {samples.shape}")
        samples = samples.reshape(len(samples), -1) if samples.ndim != 2 else samples
        if samples.shape[0] < samples.shape[1]:  # (channels, samples)
            samples = samples.T
    return np.ascontiguousarray(samples.mean(axis=1), dtype=np.float32), int(sample_rate)


class _Stream:
    """Audio chunks from the streaming worker thread to the caller.

    The worker runs the native call (GIL released); the caller blocks on the
    queue (GIL released). Setting ``stop`` makes the audio callback return 0,
    aborting the native call, so an abandoned stream always unwinds.
    """

    def __init__(self):
        self.chunks = queue.Queue(maxsize=32)
        self.stop = threading.Event()
        self.error = None
        self.cut_short = False

    def _put(self, item):
        while not self.stop.is_set():
            try:
                self.chunks.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def end(self):
        while not self.stop.is_set():
            try:
                self.chunks.put(None, timeout=0.1)
                return
            except queue.Full:
                continue
        # stopped: make room for the sentinel so the reader wakes up
        while True:
            try:
                self.chunks.put_nowait(None)
                return
            except queue.Full:
                try:
                    self.chunks.get_nowait()
                except queue.Empty:
                    pass

    def run(self, engine, request):
        lib, audio = engine._lib, C.c_void_p()

        def on_audio(samples, n, _):
            try:
                return int(self._put(_copy(samples, n)))
            except BaseException as e:  # queue machinery broke; surface it
                self.error = e
                return 0

        callback = _AUDIO_CB(on_audio)  # kept alive until the native call returns
        try:
            status = lib.neutts_synthesize_stream(engine._model, *request, callback, None, C.byref(audio))
            _check(lib, status)
            self.cut_short = bool(lib.neutts_audio_cut_short(audio))
        except BaseException as e:
            self.error = self.error or e
        finally:
            lib.neutts_audio_free(audio)
            engine._active_stream = None
            engine._lock.release()
            self.end()


def _copy(samples, n):
    return np.ctypeslib.as_array(samples, (n,)).copy()


class NativeMiniEngine:
    """NeuTTS Mini 1 over the C API. Local model folder only; no downloads.

    One instance serializes its own native calls (locking is per-instance
    and the GIL is released during calls), so one engine may be shared by
    many threads, and separate engines synthesize truly in parallel.
    """

    BACKBONE_FILE, DECODER_FILE, ENCODER_FILE = BACKBONE_FILE, DECODER_FILE, ENCODER_FILE
    SPEAKERS = tuple(_VOICES)
    sample_rate = SAMPLE_RATE

    def __init__(self, backbone_repo, language="en", seed=None, n_threads=0, neural_engine="background"):
        if neural_engine not in _NEURAL_ENGINE:
            raise ValueError(f"neural_engine must be one of {list(_NEURAL_ENGINE)}")
        folder = Path(backbone_repo)
        if not folder.is_dir():
            raise ValueError(
                f"backbone_repo must be a local folder with the NeuTTS GGUF files, not {backbone_repo!r} "
                "(say48 never downloads models; use an embed-mode .ttsrx bundle or models_dir=)"
            )
        missing = [f for f in (BACKBONE_FILE, DECODER_FILE) if not (folder / f).is_file()]
        if missing:
            raise FileNotFoundError(f"missing model files in {folder}: {missing}")

        self._seed = _check_seed(seed)
        self._lock = threading.Lock()
        self._stream_owner = None
        self._active_stream = None
        self._open_voices = {}
        self._added = {}
        self._closed = False
        self._model = C.c_void_p()

        self._lib = _load_library()
        self._folder = folder
        self._repo = str(folder)
        options = self._lib.neutts_options_default()
        options.n_threads = int(n_threads)
        options.data_dir = os.fsencode(_DATA_DIR)
        options.neural_engine = _NEURAL_ENGINE[neural_engine]
        options.telemetry = 0
        _check(
            self._lib,
            self._lib.neutts_model_open(
                os.fsencode(folder / BACKBONE_FILE),
                os.fsencode(folder / DECODER_FILE),
                C.byref(options),
                C.byref(self._model),
            ),
        )
        self.language = self._check_language(language)

    # -- locking ------------------------------------------------------------
    def _acquire_turn(self):
        if not self._lock.acquire(blocking=False):
            if self._stream_owner == threading.get_ident():
                if not self._lock.acquire(timeout=5.0):
                    raise RuntimeError(
                        "a stream is still open: read it to its end, or close it, first"
                    )
            else:
                self._lock.acquire()
        if not self._model:
            self._lock.release()
            raise ValueError("the model is closed")

    def _release_turn(self):
        self._lock.release()

    # -- voices -------------------------------------------------------------
    def _require_japanese(self):
        dictionary = self._folder / "japanese" / "sys.dic"
        if not dictionary.is_file():
            raise FileNotFoundError(
                f"Japanese needs its dictionary in {dictionary.parent}: "
                "place the `japanese` folder from the NeuTTS model files there"
            )

    def _check_language(self, language):
        code = _c_text(language)
        if _base(language) == "ja":
            self._require_japanese()
        self._acquire_turn()
        try:
            supported = self._lib.neutts_supports_language(self._model, code)
        finally:
            self._release_turn()
        if supported:
            return language
        raise ValueError(f"Unsupported language '{language}'.")

    def _speaker(self, speaker, language):
        if speaker is None:
            speaker = next(
                (n for n, v in _VOICES.items() if v["language"] == _base(language)), "amelia"
            )
        if speaker not in _VOICES and speaker not in self._added:
            raise ValueError(f"Unknown speaker '{speaker}'. Available speakers: {[*self.SPEAKERS, *self._added]}")
        if speaker in _VOICES and _VOICES[speaker]["language"] == "ja":
            self._require_japanese()
        return speaker

    def _open(self, speaker):
        """The speaker's voice handle. Caller must hold the turn."""
        if speaker not in self._open_voices:
            if speaker not in _VOICES:
                raise ValueError(f"Unknown speaker '{speaker}'")
            info, voice = _VOICES[speaker], C.c_void_p()
            _check(
                self._lib,
                self._lib.neutts_voice_open(
                    self._model,
                    os.fsencode(_VOICES_DIR / f"{speaker}.mtv"),
                    info["transcript"].encode("utf-8"),
                    info["language"].encode(),
                    C.byref(voice),
                ),
            )
            self._open_voices[speaker] = voice
        return self._open_voices[speaker]

    def _open_added(self, name, path, transcript, language):
        voice = C.c_void_p()
        self._acquire_turn()
        try:
            _check(
                self._lib,
                self._lib.neutts_voice_open(
                    self._model,
                    os.fsencode(path),
                    _c_text(transcript),
                    _c_text(language),
                    C.byref(voice),
                ),
            )
            old = self._open_voices.pop(name, None)
            if old:
                self._lib.neutts_voice_close(old)
            self._open_voices[name] = voice
            self._added[name] = language
        finally:
            self._release_turn()

    def _find_encoder(self):
        path = self._folder / ENCODER_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"cloning a voice needs {ENCODER_FILE} in the model folder {self._folder} "
                "(embed-mode .ttsrx bundles carry it)"
            )
        return str(path)

    def add_voice(self, name, audio, transcript, language=None, save_as=None):
        """Clone a voice from a recording (or open an existing .mtv), as upstream."""
        if not isinstance(name, str):
            raise TypeError(f"name must be a str, not {type(name).__name__}")
        if not name:
            raise ValueError("name is empty")
        if name in _VOICES:
            raise ValueError(f"'{name}' is one of the built-in speakers: choose another name")
        if save_as is not None and not str(save_as).lower().endswith(".mtv"):
            raise ValueError("save_as must name a .mtv file, which add_voice can open again")
        if save_as is not None and not os.path.isdir(os.path.dirname(os.path.abspath(save_as))):
            raise FileNotFoundError(f"save_as: there is no folder {os.path.dirname(os.path.abspath(save_as))}")
        language = self.language if language is None else self._check_language(language)
        if isinstance(audio, (str, os.PathLike)) and str(audio).lower().endswith(".mtv"):
            if save_as is not None:
                raise ValueError("save_as is for a recording: this voice is in a file already")
            self._open_added(name, audio, transcript, language)
            return
        samples, sample_rate = _mono(audio)
        encoder = self._find_encoder()
        found = C.c_uint32()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "voice.mtv") if save_as is None else save_as
            self._acquire_turn()
            try:
                status = self._lib.neutts_voice_create_ex(
                    self._model,
                    os.fsencode(encoder),
                    samples.ctypes.data_as(C.POINTER(C.c_float)),
                    len(samples),
                    sample_rate,
                    _c_text(transcript),
                    _c_text(language),
                    os.fsencode(path),
                    C.byref(found),
                )
                try:
                    _check(self._lib, status)
                except ValueError as error:
                    raise _hinted(error, _c_text(transcript), _c_text(language)) from None
            finally:
                self._release_turn()
            self._open_added(name, path, transcript, language)
        for bit, message in _VOICE_WARNINGS:
            if found.value & bit:
                warnings.warn(message, stacklevel=2)

    def remove_voice(self, name):
        self._acquire_turn()
        try:
            if name not in self._added:
                raise ValueError(f"'{name}' isn't a voice that add_voice added")
            del self._added[name]
            self._lib.neutts_voice_close(self._open_voices.pop(name))
        finally:
            self._release_turn()

    # -- synthesis ----------------------------------------------------------
    def _call_seed(self):
        return self._seed if self._seed is not None else random.randint(0, 2**64 - 1)

    def _request(self, text, speaker, language):
        language = self.language if language is None else self._check_language(language)
        return (
            self._speaker(speaker, language),
            _c_text(text),
            _c_text(language),
            self._call_seed(),
        )

    def infer(self, text, speaker=None, language=None):
        speaker, text_b, lang_b, seed = self._request(text, speaker, language)
        audio = C.c_void_p()
        self._acquire_turn()
        try:
            voice = self._open(speaker)
            try:
                _check(
                    self._lib,
                    self._lib.neutts_synthesize(self._model, voice, text_b, lang_b, seed, C.byref(audio)),
                )
            except ValueError as error:
                raise _hinted(error, text_b, lang_b) from None
        finally:
            self._release_turn()
        try:
            if self._lib.neutts_audio_cut_short(audio):
                warnings.warn(_CUT_SHORT, stacklevel=2)
            n = C.c_size_t()
            return _copy(self._lib.neutts_audio_samples(audio, C.byref(n)), n.value)
        finally:
            self._lib.neutts_audio_free(audio)

    def infer_stream(self, text, speaker=None, language=None):
        speaker, text_b, lang_b, seed = self._request(text, speaker, language)
        stream = _Stream()
        self._acquire_turn()
        try:
            voice = self._open(speaker)
        except BaseException:
            self._release_turn()
            raise
        self._stream_owner = threading.get_ident()
        self._active_stream = stream
        thread = threading.Thread(
            target=stream.run, args=(self, (voice, text_b, lang_b, seed)), name="say48-tts-stream", daemon=True
        )
        thread.start()
        abandoned = False
        try:
            while True:
                chunk = stream.chunks.get()  # GIL released while waiting
                if chunk is None:
                    break
                yield chunk
        except GeneratorExit:
            abandoned = True
            raise
        finally:
            stream.stop.set()
            thread.join()
            self._stream_owner = None
        if stream.error is not None and not abandoned:
            raise stream.error
        if stream.cut_short:
            warnings.warn(_CUT_SHORT, stacklevel=2)

    def warmup(self):
        self.infer("Warming up.", language="en")

    # -- lifecycle ------------------------------------------------------------
    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._active_stream is not None:
            self._active_stream.stop.set()
        self._acquire_turn()
        try:
            for voice in self._open_voices.values():
                self._lib.neutts_voice_close(voice)
            self._open_voices.clear()
            if self._model:
                self._lib.neutts_model_close(self._model)
                self._model = C.c_void_p()
        finally:
            self._release_turn()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
