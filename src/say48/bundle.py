"""Import ``.ttsrx`` bundles into the library.

A ``.ttsrx`` file (see ``tools/ttsrx.py``) packages the NeuTTS GGUF models,
SpeechSR weights, and optionally a cloned voice. ``load_bundle`` extracts it
to a content-addressed cache and resolves every path the engines need::

    from say48 import load_bundle

    bundle = load_bundle("say48.ttsrx")
    sr = bundle.speech_sr()                       # native SpeechSR (bundled weights)
    y48 = sr.forward(x16)

    tts = bundle.voice_tts(super_resolve=True)    # NeuTTS from the bundle (+ its voice, if any)
    wav = tts.generate("Hello there.")
"""

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Bundle", "load_bundle"]


def _cache_root():
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(base) / "say48" / "cache"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _legacy_snapshot(repo, revision):
    """Local GGUFs from a pre-existing download cache, if present.

    Pure filesystem lookup (no Hugging Face package, no network): keeps
    reference bundles working for users whose model files are already in
    the old cache layout ``~/.cache/huggingface/hub/models--<repo>/...``.
    """
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    snap = Path(home) / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    return snap if snap.is_dir() else None


@dataclass(frozen=True)
class Bundle:
    """Resolved paths and metadata for an imported ``.ttsrx`` bundle."""

    path: Path
    manifest: dict
    cache_dir: Path
    models_dir: Path | None = None
    sr_bin: Path | None = None
    sr_txt: Path | None = None
    sr_ckpt: Path | None = None
    sr_config: Path | None = None
    voice_name: str | None = None
    voice_file: Path | None = None
    voice_transcript: str | None = None
    voice_language: str | None = None
    # Voice-cloning encoder (only needed while cloning): inside the bundle
    # when present, else the loose file sitting next to the .ttsrx.
    encoder_file: Path | None = None

    def speech_sr(self, **kwargs):
        """Build a :class:`say48.SpeechSR` from the bundled exported weights.

        Falls back to the weights shipped inside the installed package when
        the bundle predates the fp32 export entries.
        """
        from .sr import SpeechSR

        kwargs.setdefault(
            "weights_bin", str(self.sr_bin) if self.sr_bin and self.sr_bin.exists() else None
        )
        kwargs.setdefault(
            "weights_txt", str(self.sr_txt) if self.sr_txt and self.sr_txt.exists() else None
        )
        return SpeechSR(**kwargs)

    def voice_tts(self, super_resolve=False, seed=None, language="en", **kwargs):
        """Build a :class:`say48.VoiceTTS` using this bundle's engine files
        (and its cloned voice, if the bundle carries one).

        ``models_dir=`` may override the bundle's folder (e.g. for a
        reference bundle whose GGUFs live elsewhere)."""
        from .tts import VoiceTTS

        kwargs.setdefault("models_dir", str(self.models_dir) if self.models_dir else None)
        return VoiceTTS(
            self.voice_file,
            transcript=self.voice_transcript,
            language=self.voice_language or language,
            seed=seed,
            super_resolve=super_resolve,
            **kwargs,
        )


def load_bundle(path, cache_dir=None):
    """Import a ``.ttsrx`` bundle.

    Extracts embedded files to a content-addressed cache (skipped when already
    present) and resolves model/weight/voice paths. For ``reference`` bundles
    the GGUFs are looked up, filesystem-only, in a pre-existing local cache
    at the manifest's revision (``models_dir`` is ``None`` if not found —
    pass a folder via ``bundle.voice_tts(models_dir=...)`` or
    ``$SAY48_MODELS_DIR``). Nothing is ever downloaded.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"bundle not found: {path}")

    try:
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
    except (zipfile.BadZipFile, KeyError) as e:
        raise ValueError(f"{path} is not a .ttsrx bundle (missing manifest.json)") from e
    if manifest.get("format") != "ttsrx":
        raise ValueError(f"{path} is not a .ttsrx bundle (format={manifest.get('format')!r})")

    cache = Path(cache_dir) / _sha256_file(path)[:16] if cache_dir else _cache_root() / _sha256_file(path)[:16]
    cache.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name == "manifest.json":
                continue
            dest = cache / name
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)

    tts = manifest.get("tts", {})
    if manifest.get("mode") == "embed":
        models_dir = cache / "models"
    else:
        models_dir = _legacy_snapshot(tts.get("repo", ""), tts.get("revision", ""))

    sr = manifest.get("sr", {})
    entry = lambda key: cache / sr[key] if sr.get(key) else None

    voice = manifest.get("voice")

    encoder_file = None
    for fname, info in (tts.get("files") or {}).items():
        if fname.endswith("voice-encoder-q8_0.gguf"):
            p = cache / info["bundle_path"] if info.get("bundle_path") else _legacy_snapshot(tts.get("repo", ""), tts.get("revision", ""))
            encoder_file = (p / fname) if p and not str(p).endswith(fname) else p
            break
    if encoder_file is None:
        sibling = path.parent / "neutts-voice-encoder-q8_0.gguf"
        encoder_file = sibling if sibling.exists() else None

    return Bundle(
        path=path,
        manifest=manifest,
        cache_dir=cache,
        models_dir=models_dir,
        sr_bin=entry("f32_bin"),
        sr_txt=entry("f32_txt"),
        sr_ckpt=entry("ckpt"),
        sr_config=entry("config"),
        voice_name=voice.get("name") if voice else None,
        voice_file=(cache / voice["bundle_path"]) if voice else None,
        voice_transcript=voice.get("transcript") if voice else None,
        voice_language=voice.get("language") if voice else None,
        encoder_file=encoder_file,
    )
