"""Multithreaded consumption: native calls release the GIL, instances are
separately lockable, and shared instances are safe to call from many threads.

The SR tests run anywhere. The native-TTS tests need the vendored runtime
(tools/fetch_neutts_runtime.py) plus local GGUFs (model_bundle/), and skip
where those are absent (e.g. CI).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import say48

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "model_bundle"
TTS_READY = (
    (MODELS / "neutts-backbone-q8_0.gguf").is_file()
    and (ROOT / "src/say48/_neutts/voices/voices.json").is_file()
    and (MODELS / "say48.ttsrx").is_file()
)
tts_only = pytest.mark.skipif(not TTS_READY, reason="vendored runtime / local GGUFs not fetched")


def sine(freq=440.0, seconds=0.5, sr=16000):
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_sr_shared_instance_concurrent_calls():
    sr = say48.SpeechSR(core=0, ctx=0)
    x = sine()
    expected = sr.forward(x)
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda _: sr.forward(x), range(8)))
    for y in results:
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-6)


def test_sr_separate_instances_in_parallel():
    x = sine(seconds=0.25)

    def run(_):
        with say48.SpeechSR(core=0, ctx=0) as sr:
            return sr.forward(x)

    with ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(run, range(3)))
    assert all(y.shape == expected_shape(x) for y in results)
    np.testing.assert_allclose(results[0], results[1], rtol=0, atol=1e-6)


def expected_shape(x):
    return (3 * len(x),)


@tts_only
def test_tts_separate_engines_in_parallel():
    from say48._neutts_engine import NativeMiniEngine

    def run(text):
        engine = NativeMiniEngine(str(MODELS), seed=1)
        try:
            return engine.infer(text, speaker="amelia")
        finally:
            engine.close()

    with ThreadPoolExecutor(max_workers=2) as ex:
        outs = list(ex.map(run, ["Hello from thread one.", "Hello from thread two."]))
    for wav in outs:
        assert len(wav) > 24000
        assert np.isfinite(wav).all()
        assert np.max(np.abs(wav)) > 0.05


@tts_only
def test_tts_shared_engine_concurrent_calls_and_stream():
    from say48._neutts_engine import NativeMiniEngine

    engine = NativeMiniEngine(str(MODELS), seed=3)
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            outs = list(ex.map(lambda _: engine.infer("Shared engine call.", speaker="oscar"), range(4)))
        assert all(len(w) > 0 and np.isfinite(w).all() for w in outs)
        chunks = list(engine.infer_stream("Streaming after parallel calls.", speaker="oscar"))
        assert sum(len(c) for c in chunks) > 0
    finally:
        engine.close()


@tts_only
def test_ttsrx_bundle_end_to_end():
    bundle = say48.load_bundle(MODELS / "say48.ttsrx")
    sr = bundle.speech_sr()
    y = sr.forward(np.zeros(1600, dtype=np.float32))
    assert y.shape == (4800,)

    tts = bundle.voice_tts(super_resolve=True, seed=7)
    try:
        wav = tts.generate("Hello there.")
        assert tts.sample_rate == 48000
        assert len(wav) > 24000
        assert np.isfinite(wav).all()
        assert np.max(np.abs(wav)) > 0.05
    finally:
        tts.close()
