"""Speak text in a voice with NeuTTS Mini 1, then upsample to 48 kHz with SpeechSR-48k.

The two models need different environments (NeuTTS: numpy>=2, no torch;
SpeechSR: torch 2.2), so this script runs each stage in its own venv.

Usage:
    .venv\\Scripts\\python.exe say48.py BO "Hello there."
    .venv\\Scripts\\python.exe say48.py amelia "Hello there." --out hi.wav
    .venv\\Scripts\\python.exe say48.py BO "Hello there." --no-sr
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TTS_PY = os.path.join(ROOT, "apps", "neutts", ".venv", "Scripts", "python.exe")
TTS_STAGE = os.path.join(ROOT, "apps", "neutts", "tts_stage.py")
TTS_STREAM = os.path.join(ROOT, "apps", "neutts", "tts_stream_stage.py")
SR_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
SR_STAGE = os.path.join(ROOT, "apps", "speechsr_torch", "run_speechsr.py")
SR_PLAY = os.path.join(ROOT, "apps", "speechsr_torch", "sr_play_stage.py")
TMP_PARENT = r"C:\Users\arjun\AppData\Local\Temp\opencode"


def hf_snapshot(repo, revision):
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    snap = os.path.join(home, "hub", "models--" + repo.replace("/", "--"), "snapshots", revision)
    return snap if os.path.isdir(snap) else None


def resolve_bundle(path):
    """Unpack a .ttsrx (embedded entries go to a content-addressed cache)."""
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        if manifest.get("format") != "ttsrx":
            raise SystemExit(f"{path} is not a ttsrx bundle")

        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        cache = os.path.join(
            os.environ.get("LOCALAPPDATA", tempfile.gettempdir()),
            "say48", "cache", digest.hexdigest()[:16],
        )
        os.makedirs(cache, exist_ok=True)
        for name in z.namelist():
            if name == "manifest.json":
                continue
            dest = os.path.join(cache, name)
            if os.path.exists(dest):
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(name) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)

    if manifest["mode"] == "embed":
        models_dir = os.path.join(cache, "models")
    else:
        models_dir = hf_snapshot(manifest["tts"]["repo"], manifest["tts"]["revision"])
        if models_dir is None:
            print("[say48] warning: bundle models not in the HF cache; the engine will resolve the repo itself")

    voice = manifest.get("voice")
    return {
        "models_dir": models_dir,
        "voice_file": os.path.join(cache, voice["bundle_path"]) if voice else None,
        "voice_transcript": voice["transcript"] if voice else None,
        "language": voice.get("language") if voice else None,
        "sr_ckpt": os.path.join(cache, manifest["sr"]["ckpt"]),
    }


def bundle_args(paths):
    """CLI args for the TTS stages and the SR stages from resolve_bundle()."""
    tts = []
    if paths.get("voice_file"):
        tts += ["--voice-file", paths["voice_file"], "--voice-transcript", paths["voice_transcript"]]
    if paths["models_dir"]:
        tts += ["--models-dir", paths["models_dir"]]
    if paths["language"]:
        tts += ["--language", paths["language"]]
    return tts, ["--ckpt_sr48", paths["sr_ckpt"]], ["--ckpt", paths["sr_ckpt"]]


def main():
    parser = argparse.ArgumentParser(
        description="TTS with NeuTTS Mini 1 + super-resolution to 48 kHz with SpeechSR-48k.",
    )
    parser.add_argument("speaker", help='voice name, e.g. "BO", or a stock voice such as "amelia"')
    parser.add_argument("text", help="what to say")
    parser.add_argument("--out", default=None, help="output wav (default: <speaker>_48k.wav)")
    parser.add_argument("--seed", type=int, default=None, help="TTS random seed")
    parser.add_argument("--no-sr", action="store_true", help="skip super-resolution, keep 24 kHz")
    parser.add_argument(
        "--play", action="store_true", help="speak out loud in realtime (streaming SR), instead of writing a file"
    )
    parser.add_argument("--device", default=None, help="output device for --play")
    parser.add_argument("--bundle", default=None, help="a .ttsrx bundle (voice + model paths + SR weights)")
    args = parser.parse_args()

    for path in (TTS_PY, SR_PY):
        if not os.path.isfile(path):
            raise SystemExit(f"missing python: {path}")

    if args.play and args.no_sr:
        raise SystemExit("--play always streams through SpeechSR; drop --no-sr")

    if args.bundle:
        paths = resolve_bundle(args.bundle)
        tts_bundle, sr_bundle, sr_play_bundle = bundle_args(paths)
    else:
        tts_bundle, sr_bundle, sr_play_bundle = [], [], []

    if args.play:
        tts_cmd = [TTS_PY, TTS_STREAM, "--speaker", args.speaker, "--text", args.text] + tts_bundle
        if args.seed is not None:
            tts_cmd += ["--seed", str(args.seed)]
        sr_cmd = [SR_PY, SR_PLAY] + sr_play_bundle
        if args.out:
            sr_cmd += ["--save", args.out]
        if args.device:
            sr_cmd += ["--device", args.device]

        t0 = time.perf_counter()
        tts_proc = subprocess.Popen(tts_cmd, stdout=subprocess.PIPE)
        try:
            sr_proc = subprocess.Popen(sr_cmd, stdin=tts_proc.stdout)
        finally:
            tts_proc.stdout.close()  # let the TTS process see EOF if SR exits early

        rc_sr = sr_proc.wait()
        rc_tts = tts_proc.wait()
        if rc_tts != 0 or rc_sr != 0:
            raise SystemExit(f"pipeline failed (tts rc={rc_tts}, sr rc={rc_sr})")
        print(f"[say48] played in {time.perf_counter() - t0:.2f} s")
        return

    out = args.out or f"{args.speaker}_{'24k' if args.no_sr else '48k'}.wav"
    tmp_parent = TMP_PARENT if os.path.isdir(TMP_PARENT) else None

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp:
        wav24 = os.path.join(tmp, "tts_24k.wav")

        cmd = [TTS_PY, TTS_STAGE, "--speaker", args.speaker, "--text", args.text, "--out", wav24] + tts_bundle
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        subprocess.run(cmd, check=True)

        if args.no_sr:
            shutil.copyfile(wav24, out)
        else:
            subprocess.run(
                [SR_PY, SR_STAGE, "--input_speech", wav24, "--output_path", out] + sr_bundle,
                check=True,
            )

    print(f"[say48] total {time.perf_counter() - t0:.2f} s -> {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
