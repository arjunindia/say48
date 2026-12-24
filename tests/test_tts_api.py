"""Tests for the clone/load/synthesize API, with a fake `neutts` engine."""

import json
import sys
import types

import numpy as np
import pytest


class FakeNeuTTSMini:
    SPEAKERS = ("amelia", "oscar")
    sample_rate = 24000
    instances = []
    calls = []

    def __init__(self, seed=None, **kwargs):
        self._seed = seed
        self.closed = False
        FakeNeuTTSMini.instances.append(self)

    def add_voice(self, name, audio, transcript, language=None, save_as=None):
        FakeNeuTTSMini.calls.append(("add_voice", name, str(audio), transcript, language, save_as))
        if save_as:
            with open(save_as, "wb") as f:
                f.write(b"fake-voice-vector")

    def infer(self, text, speaker=None, language=None):
        FakeNeuTTSMini.calls.append(("infer", text, speaker))
        return np.full(2400, 0.1, dtype=np.float32)

    def infer_stream(self, text, speaker=None, language=None):
        FakeNeuTTSMini.calls.append(("stream", text, speaker))
        yield np.full(1200, 0.1, dtype=np.float32)
        yield np.full(1200, 0.2, dtype=np.float32)

    def close(self):
        self.closed = True


@pytest.fixture()
def fake_neutts(monkeypatch):
    FakeNeuTTSMini.instances.clear()
    FakeNeuTTSMini.calls.clear()
    mod = types.ModuleType("neutts")
    mod.NeuTTSMini = FakeNeuTTSMini
    monkeypatch.setitem(sys.modules, "neutts", mod)
    return FakeNeuTTSMini


def test_clone_voice_saves_vector_and_sidecar(fake_neutts, tmp_path):
    import say48

    out = say48.clone_voice("rec.wav", "the exact words", tmp_path / "me.mtv")
    assert out.exists()
    add = [c for c in fake_neutts.calls if c[0] == "add_voice"]
    assert add and add[0][1] == "me" and add[0][5] == str(tmp_path / "me.mtv")
    meta = json.loads((tmp_path / "me.mtv.json").read_text())
    assert meta["transcript"] == "the exact words"


def test_load_and_generate(fake_neutts, tmp_path):
    import say48

    voice = say48.clone_voice("rec.wav", "the exact words", tmp_path / "me.mtv")

    tts = say48.VoiceTTS(voice)  # transcript recovered from the sidecar
    wav = tts.generate("Hello there. How are you?")
    # two sentences of 2400 + one 100 ms gap (2400) = 7200 samples @24k
    assert wav.shape == (7200,)
    assert tts.sample_rate == 24000
    infers = [c for c in fake_neutts.calls if c[0] == "infer"]
    assert [c[1] for c in infers] == ["Hello there.", "How are you?"]
    assert all(c[2] == "me" for c in infers)


def test_create_voice_from_wav_returns_name_uid(fake_neutts, tmp_path):
    import say48

    tts = say48.VoiceTTS()
    result = tts.create_voice_from_wav("rec.wav", tmp_path / "bob.mtv", "words words")
    assert result["name"] == "bob"
    assert result["uid"] == str(tmp_path / "bob.mtv")


def test_generate_with_voice_id_and_stream(fake_neutts, tmp_path):
    import say48

    (tmp_path / "x.mtv").write_bytes(b"v")
    (tmp_path / "x.mtv.json").write_text(json.dumps({"transcript": "abc"}))
    tts = say48.VoiceTTS(super_resolve=False)
    wav = tts.generate("Hi.", voice_id=str(tmp_path / "x.mtv"))
    assert wav.shape == (2400,)
    chunks = list(tts.stream("Hi.", voice_id=str(tmp_path / "x.mtv")))
    assert sum(len(c) for c in chunks) == 2400


def test_clone_closes_engine_and_copies_encoder(fake_neutts, tmp_path, monkeypatch):
    import say48

    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(fake_neutts, "_folder", str(models), raising=False)
    encoder = tmp_path / "neutts-voice-encoder-q8_0.gguf"
    encoder.write_bytes(b"encoder")

    say48.clone_voice("rec.wav", "words", tmp_path / "v.mtvx", encoder_path=encoder)

    assert (models / "neutts-voice-encoder-q8_0.gguf").read_bytes() == b"encoder"
    assert fake_neutts.instances[-1].closed  # cloning engine unloaded afterwards


def test_clone_to_mtvx_single_file(fake_neutts, tmp_path):
    import say48

    out = say48.clone_voice("rec.wav", "the exact words", tmp_path / "me.mtvx")
    raw = out.read_bytes()
    assert raw[:4] == b"MTVX"
    assert not (tmp_path / "me.mtvx.json").exists()  # no sidecar needed

    mtv_path, meta = say48.unpack_voice(out, tmp_path / "extracted.mtv")
    assert mtv_path.read_bytes() == b"fake-voice-vector"
    assert meta["transcript"] == "the exact words"
    assert meta["name"] == "me"


def test_pack_existing_mtv_and_load(fake_neutts, tmp_path):
    import say48

    src = tmp_path / "orig.mtv"
    src.write_bytes(b"vector-bytes")
    packed = say48.pack_voice(src, tmp_path / "packed.mtvx", transcript="words spoken")

    tts = say48.VoiceTTS(packed)
    wav = tts.generate("Hi.")
    assert wav.shape == (2400,)
    add = [c for c in fake_neutts.calls if c[0] == "add_voice"]
    # engine receives the extracted .mtv, not the .mtvx container
    assert add[0][2].endswith(".mtv") and add[0][3] == "words spoken"


def test_mtvx_checksum_mismatch_detected(tmp_path):
    import say48

    src = tmp_path / "orig.mtv"
    src.write_bytes(b"vector-bytes")
    packed = say48.pack_voice(src, tmp_path / "packed.mtvx", transcript="words")
    raw = bytearray(packed.read_bytes())
    raw[-1] ^= 0xFF
    packed.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="checksum"):
        say48.unpack_voice(packed, tmp_path / "out.mtv")


def test_missing_neutts_gives_install_hint(monkeypatch):
    import say48

    monkeypatch.setitem(sys.modules, "neutts", None)
    with pytest.raises(ImportError, match=r"say48\[tts\]"):
        say48.clone_voice("rec.wav", "words", "out.mtv")
