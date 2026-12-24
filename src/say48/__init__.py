"""say48: NeuTTS Mini 1 + native SpeechSR-48k super-resolution, on CPU.

The speech super-resolution engine is a hand-written C/AVX2 port of the
HierSpeech++ SpeechSR-48k generator (16 kHz -> 48 kHz); see `say48.sr` and the
repository README for the full TTS + SR stack.
"""

from .bundle import Bundle, load_bundle
from .sr import MODEL_SR, OUTPUT_SR, SpeechSR, StreamingSpeechSR, __version__
from .tts import VoiceTTS, clone_voice, float_to_pcm16, pack_voice, synthesize, unpack_voice, wav_bytes

__all__ = [
    "SpeechSR",
    "StreamingSpeechSR",
    "VoiceTTS",
    "clone_voice",
    "pack_voice",
    "unpack_voice",
    "synthesize",
    "float_to_pcm16",
    "wav_bytes",
    "Bundle",
    "load_bundle",
    "MODEL_SR",
    "OUTPUT_SR",
    "__version__",
]
