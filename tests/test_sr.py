import numpy as np
import pytest

import say48


@pytest.fixture(scope="module")
def sr():
    model = say48.SpeechSR(core=0, ctx=0)
    yield model
    model.close()


def sine(freq=440.0, seconds=1.0, sr=16000):
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_forward_shape_and_finite(sr):
    x = sine()
    y = sr.forward(x)
    assert y.shape == (3 * len(x),)
    assert y.dtype == np.float32
    assert np.isfinite(y).all()
    assert np.max(np.abs(y)) > 0.1  # not silence


def test_forward_callable_and_into(sr):
    x = sine(seconds=0.25)
    y = sr(x)
    out = np.empty_like(y)
    sr.forward_into(x, out)
    np.testing.assert_allclose(out, y, rtol=0, atol=1e-6)


def test_forward_empty(sr):
    assert sr.forward(np.zeros(0, dtype=np.float32)).shape == (0,)


def test_forward_rejects_bad_shape(sr):
    with pytest.raises((ValueError, TypeError)):
        sr.forward(np.zeros((2, 100), dtype=np.float32))


def test_streaming_24k(sr):
    stream = say48.StreamingSpeechSR(model=sr, input_sr=24000)
    x = sine(sr=24000)
    out = [stream.process(x[i:i + 480]) for i in range(0, len(x), 480)]
    out.append(stream.flush())
    y = np.concatenate(out)
    assert 46000 < len(y) < 50000
    assert np.isfinite(y).all()
