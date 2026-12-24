"""Clone the voice in a reference wav and speak a transcript with NeuTTS Mini 1."""

import time

import soundfile as sf
from neutts import NeuTTSMini

REF_WAV = r"C:\Users\arjun\Downloads\testau.wav"
TRANSCRIPT = (
    "There are times when it's better not to pursue romance, and this is one of them. "
    "Love will be bitter now, unhappy, and unsatisfying. "
    "It is preferable to be without a romantic partner now than to be embroiled in a "
    "bitter battle of emotions."
)

tts = NeuTTSMini()

# Build the voice once and save it as testau.mtv, then reuse it.
print("cloning voice from", REF_WAV)
t0 = time.perf_counter()
tts.add_voice("testau", REF_WAV, TRANSCRIPT, save_as="testau.mtv")
print(f"voice built in {time.perf_counter() - t0:.2f} s -> testau.mtv")

t0 = time.perf_counter()
wav = tts.infer(TRANSCRIPT, speaker="testau")
dt = time.perf_counter() - t0

dur = len(wav) / tts.sample_rate
sf.write("testau_cloned.wav", wav, tts.sample_rate)
print(f"audio {dur:.2f} s, generated in {dt:.2f} s, RTF {dt / dur:.3f} ({dur / dt:.1f}x realtime)")
print("saved testau_cloned.wav")
