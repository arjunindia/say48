"""ttsrx: bundle format for the say48 runtime (NeuTTS Mini 1 + SpeechSR-48k).

A .ttsrx file is a zip holding manifest.json plus the voice (.mtv) and the
SpeechSR weights. The NeuTTS GGUF files are either embedded (--embed) or
referenced from the Hugging Face cache (default, saves ~55 MB).

Usage:
    python tools/ttsrx.py make --out say48.ttsrx [--embed] [--voice BO]
    python tools/ttsrx.py inspect say48.ttsrx
    python tools/ttsrx.py verify say48.ttsrx [--check-refs]
"""

import argparse
import hashlib
import json
import os
import sys
import zipfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEUTTS_DIR = os.path.join(ROOT, "apps", "neutts")
SR_DIR = os.path.join(ROOT, "apps", "speechsr_torch")
SR_F32_DIR = os.path.join(ROOT, "native", "weights")
HF_REPO = "neuphonic/neutts-mini-1"
# Backbone + decoder (inference) and the voice-cloning encoder (only loaded
# while cloning a voice; synthesis never touches it). Bundling all three
# makes a .ttsrx self-contained: pick one file and everything works.
TTS_FILES = [
    "neutts-backbone-q8_0.gguf",
    "neutts-decoder-q8_0.gguf",
    "neutts-voice-encoder-q8_0.gguf",
]
ENCODER_FILE = "neutts-voice-encoder-q8_0.gguf"


def hf_home():
    return os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")


def hf_snapshot():
    """(revision, snapshot dir) of the NeuTTS model in the HF cache, or (None, None)."""
    repo = os.path.join(hf_home(), "hub", "models--" + HF_REPO.replace("/", "--"))
    ref = os.path.join(repo, "refs", "main")
    if not os.path.exists(ref):
        return None, None
    with open(ref, encoding="utf-8") as f:
        rev = f.read().strip()
    return rev, os.path.join(repo, "snapshots", rev)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_info(path):
    return {"sha256": sha256(path), "size": os.path.getsize(path)}


def read_manifest(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("manifest.json"))


def cmd_make(args):
    rev, snap = hf_snapshot()
    if snap is None or not all(os.path.exists(os.path.join(snap, f)) for f in TTS_FILES):
        raise SystemExit("NeuTTS model files not found in the HF cache; run the TTS once first")

    if args.no_voice and args.voice:
        raise SystemExit("--voice and --no-voice are mutually exclusive")

    voice_manifest = None
    voice_path = None
    if not args.no_voice and args.voice:
        with open(os.path.join(NEUTTS_DIR, "voices.json"), encoding="utf-8") as f:
            voices = json.load(f)
        if args.voice not in voices:
            raise SystemExit(f"unknown voice {args.voice!r}: {', '.join(voices)}")
        voice = voices[args.voice]
        voice_path = os.path.join(NEUTTS_DIR, voice["file"])
        voice_manifest = {
            "name": args.voice,
            "bundle_path": "voices/" + os.path.basename(voice_path),
            "transcript": voice["transcript"],
            "language": voice.get("language"),
            **file_info(voice_path),
        }
    sr_ckpt = os.path.join(SR_DIR, "speechsr48k", "G_100000.pth")
    sr_cfg = os.path.join(SR_DIR, "speechsr48k", "config.json")
    sr_f32_bin = os.path.join(SR_F32_DIR, "speechsr_f32.bin")
    sr_f32_txt = os.path.join(SR_F32_DIR, "speechsr_f32.txt")

    manifest = {
        "format": "ttsrx",
        "format_version": 1,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "embed" if args.embed else "reference",
        "tts": {
            "engine": "neutts",
            "repo": HF_REPO,
            "revision": rev,
            "files": {
                f: {
                    "hf_path": f,
                    **file_info(os.path.join(snap, f)),
                    "bundle_path": f"models/{f}" if args.embed else None,
                }
                for f in TTS_FILES
            },
        },
        "voice": voice_manifest,
        "sr": {
            "engine": "hierSpeechpp-speechsr48k",
            "ckpt": "sr/G_100000.pth",
            "config": "sr/config.json",
            "ckpt_sha256": sha256(sr_ckpt),
            "ckpt_size": os.path.getsize(sr_ckpt),
            "config_sha256": sha256(sr_cfg),
            "config_size": os.path.getsize(sr_cfg),
            "f32_bin": "sr/speechsr_f32.bin",
            "f32_bin_sha256": sha256(sr_f32_bin),
            "f32_bin_size": os.path.getsize(sr_f32_bin),
            "f32_txt": "sr/speechsr_f32.txt",
            "f32_txt_sha256": sha256(sr_f32_txt),
            "f32_txt_size": os.path.getsize(sr_f32_txt),
        },
        "licenses": {
            "tts": "NeuTTS Open License 1.1 (https://huggingface.co/neuphonic/neutts-mini-1; see LICENSE)",
            "sr": "HierSpeech++ LICENSE (https://github.com/sh-lee-prml/HierSpeechpp)",
            "note": "weights are licensed, not public domain: keep bundles local, do not redistribute",
        },
    }

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
        if voice_manifest is not None:
            z.write(voice_path, voice_manifest["bundle_path"])
        z.write(sr_ckpt, manifest["sr"]["ckpt"])
        z.write(sr_cfg, manifest["sr"]["config"])
        z.write(sr_f32_bin, manifest["sr"]["f32_bin"])
        z.write(sr_f32_txt, manifest["sr"]["f32_txt"])
        license_path = os.path.join(ROOT, "model_bundle", "LICENSE")
        if os.path.exists(license_path):
            z.write(license_path, "LICENSE")
        if args.embed:
            for f in TTS_FILES:
                z.write(os.path.join(snap, f), f"models/{f}")

    print(f"wrote {args.out} ({os.path.getsize(args.out) / 2**20:.1f} MB, mode={manifest['mode']})")


def cmd_inspect(args):
    m = read_manifest(args.bundle)
    print(f"bundle   : {args.bundle}")
    print(f"format   : {m['format']} v{m['format_version']}  created {m['created']}  mode {m['mode']}")
    print(f"tts      : {m['tts']['engine']}  {m['tts']['repo']} @ {m['tts']['revision'][:12]}")
    for name, info in m["tts"]["files"].items():
        where = info["bundle_path"] or "HF cache"
        print(f"           {name:<28} {info['size'] / 2**20:>7.1f} MB  {where}")
    v = m.get("voice")
    if v:
        print(f"voice    : {v['name']}  {v['bundle_path']}  ({v['size'] / 2**10:.0f} KiB, lang {v['language']})")
    else:
        print("voice    : (none - stock voices only)")
    print(f"sr       : {m['sr']['engine']}  {m['sr']['ckpt']} ({m['sr']['ckpt_size'] / 2**20:.2f} MB)")
    with zipfile.ZipFile(args.bundle) as z:
        print("entries  : " + ", ".join(z.namelist()))


def cmd_verify(args):
    m = read_manifest(args.bundle)
    errors = []
    with zipfile.ZipFile(args.bundle) as z:
        names = set(z.namelist())
        entries = [m["sr"]["ckpt"], m["sr"]["config"]]
        if m.get("voice"):
            entries.append(m["voice"]["bundle_path"])
        for entry in entries:
            if entry not in names:
                errors.append(f"missing entry: {entry}")
        if m.get("voice") and m["voice"]["bundle_path"] in names:
            with z.open(m["voice"]["bundle_path"]) as f:
                if hashlib.sha256(f.read()).hexdigest() != m["voice"]["sha256"]:
                    errors.append("voice hash mismatch")
        sr_pairs = [("ckpt", "ckpt_sha256"), ("config", "config_sha256")]
        if m["sr"].get("f32_bin"):
            sr_pairs += [("f32_bin", "f32_bin_sha256"), ("f32_txt", "f32_txt_sha256")]
        for entry in (m["sr"]["f32_bin"], m["sr"]["f32_txt"]) if m["sr"].get("f32_bin") else ():
            if entry not in names:
                errors.append(f"missing entry: {entry}")
        for key, sha_key in sr_pairs:
            if key not in m["sr"] or m["sr"][key] not in names:
                continue
            with z.open(m["sr"][key]) as f:
                if hashlib.sha256(f.read()).hexdigest() != m["sr"][sha_key]:
                    errors.append(f"sr {key} hash mismatch")
        if m["mode"] == "embed":
            for name, info in m["tts"]["files"].items():
                if info["bundle_path"] not in names:
                    errors.append(f"missing entry: {info['bundle_path']}")
                else:
                    with z.open(info["bundle_path"]) as f:
                        if hashlib.sha256(f.read()).hexdigest() != info["sha256"]:
                            errors.append(f"tts hash mismatch: {name}")

    if args.check_refs:
        rev, snap = hf_snapshot()
        if m["mode"] == "reference":
            if rev != m["tts"]["revision"]:
                errors.append(f"HF cache revision {rev} != bundle {m['tts']['revision']}")
            for name, info in m["tts"]["files"].items():
                p = os.path.join(snap or "", name)
                if not os.path.exists(p):
                    errors.append(f"missing in HF cache: {name}")
                elif sha256(p) != info["sha256"]:
                    errors.append(f"HF cache hash mismatch: {name}")

    if errors:
        for e in errors:
            print("ERROR:", e)
        sys.exit(1)
    print(f"OK: {args.bundle} ({m['mode']} mode)" + (" incl. HF cache refs" if args.check_refs else ""))


def main():
    parser = argparse.ArgumentParser(description="ttsrx bundle tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("make", help="create a bundle")
    p.add_argument("--out", required=True)
    p.add_argument("--embed", action="store_true", help="store the GGUF files inside the bundle")
    p.add_argument("--voice", default=None, help="cloned voice to embed (default: none)")
    p.add_argument("--no-voice", action="store_true", help="explicitly ship no voice file")
    p.set_defaults(func=cmd_make)

    p = sub.add_parser("inspect", help="show what a bundle contains")
    p.add_argument("bundle")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("verify", help="check hashes and referenced files")
    p.add_argument("bundle")
    p.add_argument("--check-refs", action="store_true", help="also check the HF cache")
    p.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
