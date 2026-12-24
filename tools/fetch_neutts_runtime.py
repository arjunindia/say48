"""Fetch the vendored NeuTTS Mini 1 native runtime into ``src/say48/_neutts/``.

say48 no longer depends on the ``neutts`` Python package (which pulls in
``huggingface_hub``). Instead it binds directly to the runtime's C API
(``runtime/include/neutts.h`` in the neutts sdist) via ctypes; see
``src/say48/_neutts_engine.py``. This script downloads the matching
``neutts`` wheel from PyPI and extracts only the pieces say48 ships:

    neutts.dll / libneutts.so / libneutts.dylib   -> _neutts/
    neutts-data/**                                -> _neutts/data/
    voices/**                                     -> _neutts/voices/
    dist-info licenses (LICENSE, notices)         -> _neutts/*.txt|md

The GGUF model weights are *not* fetched: consumers supply them at runtime
(embed-mode ``.ttsrx`` bundles, a local models folder, ...).

Stdlib only. Platform wheels are py3-none (the native lib is loaded with
ctypes, independent of the CPython version):

    python tools/fetch_neutts_runtime.py             # current platform
    python tools/fetch_neutts_runtime.py --check     # verify a fetched tree
"""
import argparse
import hashlib
import json
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "src" / "say48" / "_neutts"
DEFAULT_VERSION = "2.0.0"

# (system, machine) -> (wheel filename fragment, native lib filename)
PLATFORMS = {
    ("Windows", "amd64"): ("win_amd64", "neutts.dll"),
    ("Windows", "x86_64"): ("win_amd64", "neutts.dll"),
    ("Linux", "x86_64"): ("manylinux_2_27_x86_64.manylinux_2_28_x86_64", "libneutts.so"),
    ("Linux", "amd64"): ("manylinux_2_27_x86_64.manylinux_2_28_x86_64", "libneutts.so"),
    ("Linux", "aarch64"): ("manylinux_2_27_aarch64.manylinux_2_28_aarch64", "libneutts.so"),
    ("Linux", "arm64"): ("manylinux_2_27_aarch64.manylinux_2_28_aarch64", "libneutts.so"),
    ("Darwin", "arm64"): ("macosx_11_0_arm64", "libneutts.dylib"),
}


def lib_name(system=None, machine=None):
    key = (system or platform.system(), (machine or platform.machine()).lower())
    try:
        return PLATFORMS[key][1]
    except KeyError:
        raise SystemExit(
            f"no prebuilt NeuTTS runtime for {key[0]} {key[1]} "
            "(supported: Windows x86-64, Linux x86-64/ARM64, macOS Apple silicon)"
        )


def expected(dest):
    return [dest / lib_name(), dest / "data" / "zh_g2p.bin", dest / "voices" / "voices.json"]


def check(dest):
    missing = [str(p) for p in expected(dest) if not p.is_file()]
    if missing:
        print("missing vendored NeuTTS runtime files:", file=sys.stderr)
        for p in missing:
            print("  ", p, file=sys.stderr)
        return 1
    total = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"vendored NeuTTS runtime OK in {dest} ({total / 2**20:.1f} MiB)")
    return 0


def fetch(version, dest):
    system, machine = platform.system(), platform.machine().lower()
    key = (system, machine)
    if key not in PLATFORMS:
        lib_name()  # raises with a clear message
    tag, _ = PLATFORMS[key]

    index = f"https://pypi.org/pypi/neutts/{version}/json"
    with urllib.request.urlopen(index, timeout=30) as r:
        meta = json.load(r)
    wheel = next((f for f in meta["urls"] if f["filename"].endswith(".whl") and tag in f["filename"]), None)
    if wheel is None:
        raise SystemExit(f"neutts {version} has no wheel for {tag}; see https://pypi.org/project/neutts/{version}/")
    print(f"downloading {wheel['filename']} ({wheel['size'] / 2**20:.1f} MiB) ...")
    data = urllib.request.urlopen(wheel["url"], timeout=120).read()
    digest = hashlib.sha256(data).hexdigest()
    want = wheel.get("digests", {}).get("sha256")
    if want and digest != want:
        raise SystemExit(f"sha256 mismatch for {wheel['filename']}: got {digest}, PyPI says {want}")

    import io

    z = zipfile.ZipFile(io.BytesIO(data))
    lib = PLATFORMS[key][1]
    extracted = 0
    for name in z.namelist():
        if name == f"neutts/{lib}":
            target = dest / lib
        elif name.startswith("neutts/neutts-data/"):
            target = dest / "data" / name.removeprefix("neutts/neutts-data/")
        elif name.startswith("neutts/voices/"):
            target = dest / "voices" / name.removeprefix("neutts/voices/")
        elif name.endswith(".dist-info/licenses/LICENSE"):
            target = dest / "NEUTTS_LICENSE.txt"
        elif name.endswith(".dist-info/licenses/THIRD_PARTY_NOTICES.md"):
            target = dest / "THIRD_PARTY_NOTICES.md"
        elif ".dist-info/licenses/runtime/licenses/" in name:
            target = dest / "runtime-licenses" / name.split("runtime/licenses/", 1)[1]
        else:
            continue
        if name.endswith("/"):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(z.read(name))
        extracted += 1
    print(f"extracted {extracted} files -> {dest}")
    return check(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--neutts-version", default=DEFAULT_VERSION)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--check", action="store_true", help="only verify an already-fetched tree")
    args = ap.parse_args()
    if args.check:
        sys.exit(check(args.dest))
    sys.exit(fetch(args.neutts_version, args.dest))


if __name__ == "__main__":
    main()
