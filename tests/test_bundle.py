import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

import say48
from say48 import load_bundle


def make_bundle(tmp_path, mode="reference", voice=None):
    weights = Path(say48.__file__).parent / "weights"
    path = tmp_path / "test.ttsrx"
    manifest = {
        "format": "ttsrx",
        "format_version": 1,
        "mode": mode,
        "tts": {"engine": "neutts", "repo": "neuphonic/neutts-mini-1", "revision": "0" * 40, "files": {}},
        "voice": voice,
        "sr": {
            "engine": "hierSpeechpp-speechsr48k",
            "ckpt": "sr/G_100000.pth",
            "config": "sr/config.json",
            "f32_bin": "sr/speechsr_f32.bin",
            "f32_txt": "sr/speechsr_f32.txt",
        },
    }
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        z.writestr("sr/G_100000.pth", b"dummy")
        z.writestr("sr/config.json", b"{}")
        z.write(weights / "speechsr_f32.bin", "sr/speechsr_f32.bin")
        z.write(weights / "speechsr_f32.txt", "sr/speechsr_f32.txt")
        if mode == "embed":
            z.writestr("models/neutts-backbone-q8_0.gguf", b"gguf")
    return path


def test_load_bundle_reference(tmp_path):
    bundle = load_bundle(make_bundle(tmp_path), cache_dir=tmp_path / "cache")
    assert bundle.voice_file is None
    assert bundle.sr_bin.exists() and bundle.sr_txt.exists()
    assert (bundle.cache_dir / "sr" / "G_100000.pth").exists()

    sr = bundle.speech_sr(core=0, ctx=0)
    y = sr.forward(np.zeros(1600, dtype=np.float32))
    assert y.shape == (4800,)


def test_load_bundle_embed_models_dir(tmp_path):
    bundle = load_bundle(make_bundle(tmp_path, mode="embed"), cache_dir=tmp_path / "cache")
    assert bundle.models_dir == bundle.cache_dir / "models"
    assert (bundle.models_dir / "neutts-backbone-q8_0.gguf").exists()


def test_load_bundle_resolves_embedded_encoder(tmp_path):
    path = tmp_path / "enc.ttsrx"
    weights = Path(say48.__file__).parent / "weights"
    manifest = {
        "format": "ttsrx", "format_version": 1, "mode": "embed",
        "tts": {
            "engine": "neutts", "repo": "neuphonic/neutts-mini-1", "revision": "0" * 40,
            "files": {
                "neutts-voice-encoder-q8_0.gguf": {
                    "bundle_path": "models/neutts-voice-encoder-q8_0.gguf",
                }
            },
        },
        "voice": None,
        "sr": {"ckpt": "sr/G_100000.pth", "config": "sr/config.json",
               "f32_bin": "sr/speechsr_f32.bin", "f32_txt": "sr/speechsr_f32.txt"},
    }
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        z.writestr("models/neutts-voice-encoder-q8_0.gguf", b"encoder")
        z.write(weights / "speechsr_f32.bin", "sr/speechsr_f32.bin")
        z.write(weights / "speechsr_f32.txt", "sr/speechsr_f32.txt")

    bundle = load_bundle(path, cache_dir=tmp_path / "cache")
    assert bundle.encoder_file is not None
    assert bundle.encoder_file == bundle.models_dir / "neutts-voice-encoder-q8_0.gguf"
    assert bundle.encoder_file.exists()


def test_load_bundle_rejects_non_ttsrx(tmp_path):
    path = tmp_path / "bad.ttsrx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("hello.txt", "hi")
    with pytest.raises(ValueError, match="not a .ttsrx"):
        load_bundle(path, cache_dir=tmp_path / "cache")
