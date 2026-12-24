"""Build the say48._sr CPython extension from the vendored SpeechSR C sources."""

import platform
import sys

from setuptools import Extension, setup

machine = platform.machine().lower()
is_x86 = machine in ("x86_64", "amd64", "i386", "i686", "x86")

define_macros = []
extra_compile_args = []
extra_link_args = []

if sys.platform == "win32":
    extra_compile_args += ["/O2", "/openmp"]
    if is_x86:
        extra_compile_args += ["/arch:AVX2"]
        define_macros.append(("SR_AVX2", None))
elif sys.platform == "darwin":
    # No OpenMP by default on macOS (would need libomp); the scalar/AVX2 path is used.
    extra_compile_args += ["-O3", "-std=c99"]
    if is_x86:
        extra_compile_args += ["-mavx2", "-mfma"]
        define_macros.append(("SR_AVX2", None))
else:  # Linux and other POSIX
    extra_compile_args += ["-O3", "-std=c99", "-fopenmp"]
    extra_link_args += ["-fopenmp", "-lm"]
    if is_x86:
        extra_compile_args += ["-mavx2", "-mfma"]
        define_macros.append(("SR_AVX2", None))

ext = Extension(
    "say48._sr",
    sources=["src/say48/_sr.c", "native/src/sr.c"],
    include_dirs=["native/src"],
    define_macros=define_macros,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)

setup(
    ext_modules=[ext],
    # _neutts/: vendored NeuTTS native runtime (see tools/fetch_neutts_runtime.py;
    # populated before wheel/sdist builds, absent in a bare checkout).
    package_data={
        "say48": [
            "weights/*.bin",
            "weights/*.txt",
            "_neutts/*.dll",
            "_neutts/*.so",
            "_neutts/*.dylib",
            "_neutts/*.txt",
            "_neutts/*.md",
            "_neutts/data/*.bin",
            "_neutts/data/*/*.txt",
            "_neutts/voices/*.mtv",
            "_neutts/voices/*.json",
            "_neutts/voices/*.md",
            "_neutts/runtime-licenses/*.txt",
        ]
    },
)
