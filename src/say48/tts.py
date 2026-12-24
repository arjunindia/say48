"""Voice cloning and synthesis on top of NeuTTS Mini 1.

Two operations, mirroring common TTS integrations (e.g. TwitchChatDND's
PocketTTS wrapper):

1. **Clone**: ``clone_voice(audio_path, transcript, out_path)`` — build a voice
   vector from a recording and save it. Use the single-file ``.mtvx`` format
   (metadata + vector in one file, checksum-verified); legacy ``.mtv`` +
   ``.json`` sidecars still load.
2. **Speak**: ``VoiceTTS(voice_path).generate(text)`` — load the vector and
   output audio (float32 samples; optionally super-resolved to 48 kHz).

The NeuTTS engine is the vendored native runtime (see ``_neutts_engine``);
no ``neutts`` or Hugging Face package is involved, and nothing is ever
downloaded. The GGUF model files are supplied by the caller at runtime:
pass ``models_dir=`` (a folder with the NeuTTS GGUFs), set
``SAY48_MODELS_DIR``, or load an embed-mode ``.ttsrx`` bundle
(``say48.load_bundle(...).voice_tts()``).
Only clone voices you have permission to clone.

    from say48 import clone_voice, VoiceTTS

    clone_voice("me.wav", "Every word I say in the recording.", "me.mtvx")

    tts = VoiceTTS("me.mtvx", super_resolve=True)   # 48 kHz output
    wav = tts.generate("Hello from my own computer.")
    tts.save_wav("Hello again.", "hello.wav")
"""

import hashlib
import json
import os
import random
import struct
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .text import split_sentences

__all__ = [
    "VoiceTTS",
    "clone_voice",
    "pack_voice",
    "unpack_voice",
    "synthesize",
    "float_to_pcm16",
    "wav_bytes",
]

ENGINE_SR = 24000
GAP_MS = 100


def _load_engine(seed=None, models_dir=None):
    """Build the native NeuTTS engine from a *local* GGUF folder.

    ``models_dir`` (or ``$SAY48_MODELS_DIR``, or ``load_bundle`` embed mode)
    is required — the engine never downloads anything and needs no
    Hugging Face account or token.
    """
    from ._neutts_engine import NativeMiniEngine, resolve_models_dir

    folder = resolve_models_dir(models_dir)
    kwargs = {}
    if seed is not None:
        kwargs["seed"] = seed
    return NativeMiniEngine(str(folder), **kwargs)


def _ensure_encoder(engine, encoder_path):
    """Copy the cloning encoder next to the model files if it isn't there.

    The NeuTTS engine looks for `neutts-voice-encoder-q8_0.gguf` inside its
    model folder, but only while cloning a voice from audio. Bundles carry
    it alongside the inference files; when using a bare model folder (or a
    separately downloaded encoder) it is copied into the (writable) model
    cache folder on first clone. It is never loaded for synthesis or
    .mtv/.mtvx loading.
    """
    if not encoder_path:
        return
    folder = getattr(engine, "_folder", None)
    if not folder:
        return
    dest = Path(folder) / "neutts-voice-encoder-q8_0.gguf"
    if not dest.exists():
        import shutil

        shutil.copy2(encoder_path, dest)


def _sidecar_path(voice_path):
    return Path(str(voice_path) + ".json")


def _read_sidecar(voice_path):
    p = _sidecar_path(voice_path)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _write_sidecar(voice_path, name, transcript, language):
    meta = {"name": name, "transcript": transcript, "language": language}
    with open(_sidecar_path(voice_path), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


# --------------------------------------------------------------------------
# .mtvx: single-file voice container (metadata + .mtv vector payload)
#
#   offset 0   magic b"MTVX"
#   offset 4   uint32le format version (=1)
#   offset 8   uint32le header length
#   offset 12  header JSON: {format, version, name, transcript, language,
#                            created, vector_sha256, vector_size}
#   then       the raw .mtv voice vector bytes
# --------------------------------------------------------------------------

MTVX_MAGIC = b"MTVX"
MTVX_VERSION = 1


def _voice_cache():
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(base) / "say48" / "voices"


def _write_mtvx(out_path, mtv_source, name, transcript, language):
    data = Path(mtv_source).read_bytes() if isinstance(mtv_source, (str, os.PathLike)) else bytes(mtv_source)
    header = {
        "format": "mtvx",
        "version": MTVX_VERSION,
        "name": name,
        "transcript": transcript,
        "language": language,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "vector_sha256": hashlib.sha256(data).hexdigest(),
        "vector_size": len(data),
    }
    hb = json.dumps(header).encode("utf-8")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(MTVX_MAGIC + struct.pack("<II", MTVX_VERSION, len(hb)) + hb + data)
    return Path(out_path)


def _read_mtvx(path):
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != MTVX_MAGIC:
        raise ValueError(f"{path} is not an .mtvx file (bad magic)")
    version, hlen = struct.unpack("<II", raw[4:12])
    if version != MTVX_VERSION:
        raise ValueError(f"unsupported .mtvx version {version}")
    meta = json.loads(raw[12:12 + hlen].decode("utf-8"))
    payload = raw[12 + hlen:]
    if len(payload) != meta.get("vector_size", len(payload)):
        raise ValueError("mtvx payload size mismatch (file truncated?)")
    if hashlib.sha256(payload).hexdigest() != meta.get("vector_sha256"):
        raise ValueError("mtvx payload checksum mismatch (file corrupted?)")
    return meta, payload


def unpack_voice(mtvx_path, out_path=None):
    """Extract the ``.mtv`` vector from an ``.mtvx`` file.

    Returns ``(mtv_path, metadata)``. Without ``out_path`` the vector is
    extracted into the voice cache and that path is returned.
    """
    meta, payload = _read_mtvx(mtvx_path)
    if out_path is None:
        key = hashlib.sha256(Path(mtvx_path).read_bytes()).hexdigest()[:16]
        out_path = _voice_cache() / key / (Path(mtvx_path).stem + ".mtv")
    out_path = Path(out_path)
    if not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(payload)
    return out_path, meta


def pack_voice(mtv_path, out_path, transcript=None, language=None, name=None):
    """Wrap an existing ``.mtv`` (+ optional sidecar) into a single ``.mtvx`` file."""
    mtv_path = Path(mtv_path)
    meta = _read_sidecar(mtv_path)
    transcript = transcript or meta.get("transcript")
    if not transcript:
        raise ValueError("a transcript is required to pack a voice (or clone with a sidecar)")
    language = language or meta.get("language") or "en"
    name = name or meta.get("name") or mtv_path.stem
    return _write_mtvx(out_path, mtv_path, name, transcript, language)


def _extract_mtvx_cached(path):
    return unpack_voice(path)


def _normalize(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if len(x):
        peak = np.max(np.abs(x))
        if peak > 1e-8:
            x = x / peak * 0.999
    return x


def float_to_pcm16(samples):
    """float32 samples in [-1, 1] -> little-endian 16-bit PCM bytes."""
    x = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (x * 32767.0).astype("<i2").tobytes()


def wav_bytes(samples, sample_rate=ENGINE_SR):
    """Complete in-memory WAV (16-bit PCM, mono) for the given float samples."""
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(float_to_pcm16(samples))
    return buf.getvalue()


def clone_voice(audio_path, transcript, out_path, language="en", name=None, seed=None, models_dir=None, encoder_path=None):
    """Clone a voice from a recording and save its vector to ``out_path``.

    Args:
        audio_path: recording (.wav, best 5-8 s of clean speech)
        transcript: exactly the words spoken in the recording
        out_path: where to save the voice vector (``.mtv``)
        language: language of the recording
        name: voice name (default: stem of ``out_path``)
        seed: engine seed (usually unnecessary)

    Returns the saved path. A ``<out_path>.json`` sidecar with the transcript
    is written alongside, so loading the voice later needs no transcript.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    engine = _load_engine(seed=seed, models_dir=models_dir)
    try:
        _ensure_encoder(engine, encoder_path)
        voice_name = name or out_path.stem
        if out_path.suffix == ".mtvx":
            with tempfile.TemporaryDirectory() as td:
                tmp_mtv = Path(td) / "voice.mtv"
                engine.add_voice(
                    voice_name, str(audio_path), transcript, language=language, save_as=str(tmp_mtv)
                )
                _write_mtvx(out_path, tmp_mtv, voice_name, transcript, language)
        else:
            engine.add_voice(
                voice_name, str(audio_path), transcript, language=language, save_as=str(out_path)
            )
            _write_sidecar(out_path, voice_name, transcript, language)
    finally:
        close = getattr(engine, "close", None)
        if close:
            close()
    return out_path


class VoiceTTS:
    """Load a cloned (or stock) voice once and synthesize speech with it.

    Args:
        voice: path to a ``.mtv`` voice file, or a stock voice name
            (``"amelia"``, ``"oscar"``, ...). ``None`` uses the engine default.
        transcript: words in the voice recording (only for ``.mtv`` loads;
            read from the sidecar written by :func:`clone_voice` if omitted)
        language: ``"en"`` default
        seed: fixed seed for reproducible output
        super_resolve: upsample output to 48 kHz with SpeechSR (24 kHz raw
            NeuTTS output otherwise)
        models_dir: folder with the NeuTTS GGUF files (e.g. from
            :func:`say48.load_bundle`), or ``$SAY48_MODELS_DIR``. Required
            unless a bundle/env supplies it — models are never downloaded.
    """

    def __init__(self, voice=None, transcript=None, language="en", seed=None,
                 super_resolve=False, models_dir=None, encoder_path=None):
        self.language = language
        self._seed = seed
        self._encoder_path = encoder_path
        self.super_resolve = super_resolve
        self.sample_rate = 48000 if super_resolve else ENGINE_SR
        self._engine = _load_engine(seed=seed, models_dir=models_dir)
        self._voices = {}  # path str -> registered speaker name
        self._current = None
        self._sr_model = None
        if voice is not None:
            self.load_voice(voice, transcript=transcript)

    # -- voice management ---------------------------------------------------
    def load_voice(self, voice_path, transcript=None, language=None):
        """Register a ``.mtv`` voice file (or stock name) and make it current."""
        speakers = getattr(self._engine, "SPEAKERS", ()) or ()
        if str(voice_path) in speakers and not Path(voice_path).exists():
            self._current = str(voice_path)
            return self._current

        path = Path(voice_path)
        key = str(path)
        if key in self._voices:
            self._current = self._voices[key]
            return self._current

        if path.suffix == ".mtvx":
            mtv_path, meta = _extract_mtvx_cached(path)
            transcript = transcript or meta.get("transcript")
            if not transcript:
                raise ValueError(f"mtvx file {path} carries no transcript")
            name = meta.get("name") or path.stem
            if name in speakers:
                name = f"{name}_cloned"
            self._engine.add_voice(
                name,
                str(mtv_path),
                transcript,
                language=language or meta.get("language") or self.language,
            )
            self._voices[key] = name
            self._current = name
            return name

        meta = _read_sidecar(path)
        transcript = transcript or meta.get("transcript")
        if not transcript:
            raise ValueError(
                f"a transcript is required to load voice {path} "
                "(or clone it with clone_voice(), which writes a .json sidecar)"
            )
        name = meta.get("name") or path.stem
        if name in speakers:
            name = f"{name}_cloned"
        self._engine.add_voice(
            name, str(path), transcript, language=language or meta.get("language") or self.language
        )
        self._voices[key] = name
        self._current = name
        return name

    def create_voice_from_wav(self, wav_path, out_path, transcript, language=None, name=None):
        """Clone a voice from a wav and register it (PocketTTS-style).

        Returns ``{"name": ..., "uid": <saved path>}``.
        """
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lang = language or self.language
        voice_name = name or out_path.stem
        _ensure_encoder(self._engine, self._encoder_path)
        if out_path.suffix == ".mtvx":
            with tempfile.TemporaryDirectory() as td:
                tmp_mtv = Path(td) / "voice.mtv"
                self._engine.add_voice(
                    voice_name, str(wav_path), transcript, language=lang, save_as=str(tmp_mtv)
                )
                _write_mtvx(out_path, tmp_mtv, voice_name, transcript, lang)
            name = self.load_voice(out_path, transcript=transcript)
            return {"name": name, "uid": str(out_path)}
        self._engine.add_voice(
            voice_name, str(wav_path), transcript, language=lang, save_as=str(out_path)
        )
        _write_sidecar(out_path, voice_name, transcript, lang)
        self._voices[str(out_path)] = voice_name
        self._current = voice_name
        return {"name": voice_name, "uid": str(out_path)}

    def _ensure_speaker(self, voice_id, transcript):
        if voice_id is None:
            return self._current
        return self.load_voice(voice_id, transcript=transcript)

    def _apply_seed(self, seed):
        s = seed if seed is not None else (
            self._seed if self._seed is not None else random.randint(0, 2**32 - 1)
        )
        if hasattr(self._engine, "_seed"):
            self._engine._seed = s
        return s

    # -- synthesis ------------------------------------------------------------
    def _new_sr_streamer(self):
        from .sr import SpeechSR, StreamingSpeechSR

        if self._sr_model is None:
            self._sr_model = SpeechSR()
        return StreamingSpeechSR(model=self._sr_model, input_sr=ENGINE_SR)

    def generate(self, text, voice_id=None, transcript=None, seed=None):
        """Synthesize text. Returns float32 samples at ``self.sample_rate``.

        Text is split by sentence (one shared seed per call) so long text
        doesn't drift away from the cloned voice.
        """
        speaker = self._ensure_speaker(voice_id, transcript)
        self._apply_seed(seed)
        gap = np.zeros(int(ENGINE_SR * GAP_MS / 1000), dtype=np.float32)
        parts = []
        for i, sentence in enumerate(split_sentences(text) or [text]):
            if i:
                parts.append(gap)
            parts.append(
                np.asarray(self._engine.infer(sentence, speaker=speaker), dtype=np.float32).reshape(-1)
            )
        wav24 = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

        if not self.super_resolve:
            return _normalize(wav24)
        streamer = self._new_sr_streamer()
        out = [streamer.process(wav24[i:i + 480]) for i in range(0, len(wav24), 480)]
        out.append(streamer.flush())
        return _normalize(np.concatenate([o for o in out if len(o)]))

    def stream(self, text, voice_id=None, transcript=None, seed=None):
        """Yield float32 chunks at ``self.sample_rate`` as they are generated."""
        speaker = self._ensure_speaker(voice_id, transcript)
        self._apply_seed(seed)
        gap = np.zeros(int(ENGINE_SR * GAP_MS / 1000), dtype=np.float32)
        streamer = self._new_sr_streamer() if self.super_resolve else None

        for i, sentence in enumerate(split_sentences(text) or [text]):
            if i and not self.super_resolve:
                yield gap
            if i and self.super_resolve:
                y = streamer.process(gap)
                if len(y):
                    yield y
            for chunk in self._engine.infer_stream(sentence, speaker=speaker):
                chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
                if not self.super_resolve:
                    yield chunk
                else:
                    y = streamer.process(chunk)
                    if len(y):
                        yield y
        if self.super_resolve:
            y = streamer.flush()
            if len(y):
                yield y

    def save_wav(self, text, out_path, voice_id=None, transcript=None):
        """Synthesize and write a 16-bit PCM wav. Returns the path."""
        samples = self.generate(text, voice_id=voice_id, transcript=transcript)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(float_to_pcm16(samples))
        return Path(out_path)

    def close(self):
        close = getattr(self._engine, "close", None)
        if close:
            close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def synthesize(voice_path, text, transcript=None, language="en", super_resolve=False, seed=None):
    """One-shot: load a voice file and speak ``text``. Returns float32 samples."""
    tts = VoiceTTS(voice_path, transcript=transcript, language=language,
                   seed=seed, super_resolve=super_resolve)
    try:
        return tts.generate(text)
    finally:
        tts.close()
