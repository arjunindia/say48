"""Quick NeuTTS Mini 1 test: synthesize one sentence and report timing."""

import time

import soundfile as sf
from neutts import NeuTTSMini

tts = NeuTTSMini()  # downloads the gated model on first run
print(f"sample_rate: {tts.sample_rate}")
TRANSCRIPT = (
    "There are times when it's better not to pursue romance, and this is one of them. "
    "Love will be bitter now, unhappy, and unsatisfying. "
    "It is preferable to be without a romantic partner now than to be embroiled in a "
    "bitter battle of emotions."
)
text = "Scribe outperforms every major competing ASR model in benchmark tests. Even with distant microphones, strong accents, and low-quality phone recordings, Scribe provides an industry-leading word error rate."
tts.add_voice("testau", "testau.mtv",TRANSCRIPT)
t0 = time.perf_counter()
wav = tts.infer(text, speaker="testau")
dt = time.perf_counter() - t0

dur = len(wav) / tts.sample_rate
sf.write("hello.wav", wav, tts.sample_rate)
print(f"audio {dur:.2f} s, generated in {dt:.2f} s, RTF {dt / dur:.3f} ({dur / dt:.1f}x realtime)")
print("saved hello.wav")
