#!/usr/bin/env python3
"""Benchmark say48 TTS + SpeechSR, with a phase breakdown and optional flame graph.

Designed for comparing the same machine in different conditions, e.g.:

    python bench/tts_sr_bench.py --label plugged_no_obs --runs 3
    # unplug laptop, start OBS recording
    python bench/tts_sr_bench.py --label unplugged_obs --runs 3 --flame
    python bench/tts_sr_bench.py --compare <plugged.json> <unplugged.json>

Everything runs in-process through the public VoiceTTS.generate() path (the
same path as the CLI): sentence splitting -> NeuTTS inference per sentence ->
StreamingSpeechSR (soxr resample + 80 ms overlap-save windows + C/AVX2/OpenMP
forward) -> normalize. Timers use perf_counter (wall) and process_time (CPU
time summed over all threads, so CPU/wall shows effective parallelism).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
import warnings
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is in the dev venv
    psutil = None


# ---------------------------------------------------------------------------
# Workloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Workload:
    id: str
    text: str
    language: str
    voice: str
    note: str


LONG_EN = (
    "When the rain finally stopped after three long days in the valley, the children ran "
    "outside to check the river, the old wooden bridge, and the little garden behind the "
    "school, laughing and shouting as if the whole world had suddenly become new again."
)

MIXED_LATIN = (
    "When the rain finally stopped after three long days in the valley, dijo el viejo "
    "mientras miraba el río, aber die Kinder waren schon draußen und lachten, et tout le "
    "monde riait sous les vieux arbres, mentre il vento portava profumo di terra bagnata, "
    "e então todos voltaram para casa cantando, while the river kept running past the old "
    "wooden bridge as if the whole world had suddenly become new again"
)

MIXED_CJK = (
    "When the rain finally stopped, 今日はとても良い天気ですね, aber die Kinder waren schon "
    "draußen, 今天天气非常好, et tout le monde riait, 오늘은 날씨가 정말 좋네요, while the "
    "river kept running past the old bridge."
)

WORKLOADS = [
    Workload(
        "short_en",
        "Hello there, this is a short English sentence.",
        "en",
        "amelia",
        "short single-sentence baseline",
    ),
    Workload(
        "long_en_single",
        LONG_EN,
        "en",
        "amelia",
        "long English sentence with no internal sentence break (1 sentence)",
    ),
    Workload(
        "long_en_multi",
        "When the rain finally stopped after three long days in the valley, the children ran "
        "outside. They wanted to check the river and the old wooden bridge. The little "
        "garden behind the school was full of fresh water and mud. Everyone laughed and "
        "shouted as if the whole world had suddenly become new again.",
        "en",
        "amelia",
        "same story split into 4 sentences (sentence-splitting overhead + 100 ms gaps)",
    ),
    Workload(
        "mixed_latin_long_en",
        MIXED_LATIN,
        "en",
        "amelia",
        "one 71-word sentence mixing English, Spanish, German, French, Italian, Portuguese",
    ),
    Workload(
        "mixed_cjk_long_en",
        MIXED_CJK,
        "en",
        "amelia",
        "one sentence mixing English + Japanese + Chinese + Korean text, language='en'",
    ),
    Workload(
        "mixed_cjk_long_ja",
        MIXED_CJK,
        "ja",
        "haruka",
        "same mixed CJK sentence with language='ja' (Japanese G2P path, much longer audio)",
    ),
]


# ---------------------------------------------------------------------------
# Environment + system sampling
# ---------------------------------------------------------------------------


def _cpu_name():
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _power_scheme():
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(
            ["powercfg", "/getactivescheme"], capture_output=True, timeout=5
        )
        text = (out.stdout or b"").decode("utf-8", "replace")
        if "(" in text and ")" in text:
            return text[text.rfind("(") + 1 : text.rfind(")")]
        return text.strip() or None
    except Exception:
        return None


def _obs_processes():
    if psutil is None:
        return []
    found = []
    for p in psutil.process_iter(["name", "pid"]):
        try:
            name = (p.info.get("name") or "").lower()
            if name in ("obs64.exe", "obs32.exe", "obs.exe"):
                found.append((p.info["pid"], p.info["name"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return found


def _battery():
    if psutil is None:
        return None
    try:
        return psutil.sensors_battery()
    except Exception:
        return None


def snapshot_environment():
    battery = _battery()
    obs = _obs_processes()
    mem = None
    load = None
    freq = None
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            mem = {"total_gb": round(vm.total / 1e9, 1), "available_gb": round(vm.available / 1e9, 1)}
        except Exception:
            pass
        try:
            f = psutil.cpu_freq()
            freq = {"current_mhz": round(f.current), "max_mhz": round(f.max)} if f else None
        except Exception:
            pass
        try:
            load = round(psutil.cpu_percent(interval=0.25), 1)
        except Exception:
            pass
    return {
        "ac_plugged": None if battery is None else bool(battery.power_plugged),
        "battery_percent": None if battery is None else round(battery.percent, 1),
        "obs_running": bool(obs),
        "obs_processes": [{"pid": pid, "name": name} for pid, name in obs],
        "cpu": _cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False) if psutil else None,
        "logical_cpus": psutil.cpu_count(logical=True) if psutil else os.cpu_count(),
        "cpu_freq": freq,
        "ram": mem,
        "system_cpu_percent_idle_sample": load,
        "power_scheme": _power_scheme(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "env": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OMP_WAIT_POLICY", "OMP_PROC_BIND", "SAY48_MODELS_DIR")
            if os.environ.get(k) is not None
        },
    }


class SystemSampler(threading.Thread):
    """Background CPU / battery / OBS process sampler for one measured run."""

    def __init__(self, interval=0.25):
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_event = threading.Event()
        self.cpu = []
        self.obs_cpu = []
        self.battery = []
        self.plugged = []
        self._procs = []
        if psutil is not None:
            for pid, _ in _obs_processes():
                try:
                    self._procs.append(psutil.Process(pid))
                except Exception:
                    pass
            # prime cpu_percent counters
            try:
                psutil.cpu_percent(interval=None)
                for p in self._procs:
                    p.cpu_percent(interval=None)
            except Exception:
                pass

    def run(self):
        while not self._stop_event.is_set():
            try:
                self.cpu.append(psutil.cpu_percent(interval=None))
            except Exception:
                pass
            if self._procs:
                obs = 0.0
                alive = []
                for p in self._procs:
                    try:
                        obs += p.cpu_percent(interval=None)
                        alive.append(p)
                    except Exception:
                        pass
                self._procs = alive
                self.obs_cpu.append(obs)
            b = _battery()
            if b is not None:
                self.battery.append(float(b.percent))
                self.plugged.append(bool(b.power_plugged))
            self._stop_event.wait(self.interval)

    def stop_and_summary(self):
        self._stop_event.set()
        self.join(timeout=2)

        def avg(xs):
            return round(sum(xs) / len(xs), 1) if xs else None

        return {
            "system_cpu_percent_avg": avg(self.cpu),
            "obs_cpu_percent_avg": avg(self.obs_cpu) if self.obs_cpu else (0.0 if not self._procs else None),
            "battery_percent_min": min(self.battery) if self.battery else None,
            "battery_percent_max": max(self.battery) if self.battery else None,
            "plugged_all_samples": all(self.plugged) if self.plugged else None,
            "plugged_any_sample": any(self.plugged) if self.plugged else None,
        }


# ---------------------------------------------------------------------------
# Phase instrumentation
# ---------------------------------------------------------------------------


class RunRecorder:
    def __init__(self):
        self.wall = defaultdict(float)
        self.cpu = defaultdict(float)
        self.count = defaultdict(int)
        self.samples = defaultdict(int)

    @contextmanager
    def timed(self, key, extra_samples=0):
        w0 = time.perf_counter()
        c0 = time.process_time()
        try:
            yield
        finally:
            self.wall[key] += time.perf_counter() - w0
            self.cpu[key] += time.process_time() - c0
            self.count[key] += 1
            if extra_samples:
                self.samples[key] += int(extra_samples)


class Instrument:
    """Wrap the shared engine + SR model for one measured generate() call."""

    def __init__(self, tts, rec: RunRecorder):
        self.tts = tts
        self.rec = rec
        self._restore = []

    def __enter__(self):
        rec = self.rec
        tts = self.tts
        engine = tts._engine

        # 1) TTS inference per sentence.
        orig_infer = engine.infer

        def timed_infer(text, *args, **kwargs):
            with rec.timed("tts_infer"):
                out = orig_infer(text, *args, **kwargs)
            rec.samples["tts_audio_samples"] += len(out)
            return out

        engine.infer = timed_infer
        self._restore.append(lambda: engine.__dict__.pop("infer", None))

        # 2) New SR streamer each generate(): wrap its process/resample/window/flush.
        orig_new_streamer = tts._new_sr_streamer

        def new_streamer():
            streamer = orig_new_streamer()
            model = streamer.model

            orig_resample = streamer._resample

            def timed_resample(x, last):
                with rec.timed("sr_resample"):
                    return orig_resample(x, last)

            streamer._resample = timed_resample

            orig_run_window = streamer._run_window

            def timed_run_window(n):
                with rec.timed("sr_run_window"):
                    out = orig_run_window(n)
                rec.samples["sr_window_samples_in"] += int(n)
                return out

            streamer._run_window = timed_run_window

            orig_process = streamer.process

            def timed_process(chunk):
                with rec.timed("sr_process"):
                    return orig_process(chunk)

            streamer.process = timed_process

            orig_flush = streamer.flush

            def timed_flush():
                with rec.timed("sr_flush"):
                    return orig_flush()

            streamer.flush = timed_flush

            # Native SpeechSR.forward (Python wrapper + GIL-released C/OpenMP call).
            if "forward" not in model.__dict__:
                orig_forward = model.forward

                def timed_forward(x):
                    with rec.timed("sr_forward"):
                        return orig_forward(x)

                model.forward = timed_forward
                self._restore.append(lambda: model.__dict__.pop("forward", None))
            return streamer

        tts._new_sr_streamer = new_streamer
        self._restore.append(lambda: tts.__dict__.pop("_new_sr_streamer", None))

        # 3) Sentence splitting and final normalization (both on say48.tts).
        import say48.tts as tts_mod

        orig_split = tts_mod.split_sentences

        def timed_split(text, *args, **kwargs):
            with rec.timed("split_text"):
                out = orig_split(text, *args, **kwargs)
            rec.samples["sentences"] += len(out)
            return out

        tts_mod.split_sentences = timed_split
        self._restore.append(lambda: setattr(tts_mod, "split_sentences", orig_split))

        orig_norm = tts_mod._normalize

        def timed_norm(x):
            with rec.timed("normalize"):
                return orig_norm(x)

        tts_mod._normalize = timed_norm
        self._restore.append(lambda: setattr(tts_mod, "_normalize", orig_norm))
        return self

    def __exit__(self, *exc):
        for fn in reversed(self._restore):
            try:
                fn()
            except Exception:
                pass


def _clean(s):
    # avoid tiny negative residuals from timer nesting
    return 0.0 if abs(s) < 5e-4 else s


def summarize_run(rec: RunRecorder, total_wall, total_cpu, audio_out_s, sysinfo, n_warnings):
    w = rec.wall
    c = rec.cpu
    sr_total = w["sr_process"] + w["sr_flush"]
    sr_cpu_total = c["sr_process"] + c["sr_flush"]
    sr_forward = w["sr_forward"]
    sr_resample = w["sr_resample"]
    sr_window = w["sr_run_window"]
    sr_prep = _clean(sr_window - sr_forward)
    sr_glue = _clean(sr_total - sr_resample - sr_window)
    other = _clean(total_wall - w["tts_infer"] - sr_total - w["split_text"] - w["normalize"])

    tts_audio_s = rec.samples["tts_audio_samples"] / 24000.0
    out = {
        "wall_s": total_wall,
        "cpu_s": total_cpu,
        "avg_cores": total_cpu / total_wall if total_wall > 0 else 0.0,
        "audio_s": audio_out_s,
        "rtf": total_wall / audio_out_s if audio_out_s > 0 else None,
        "realtime_x": audio_out_s / total_wall if total_wall > 0 else None,
        "sentences": rec.samples["sentences"],
        "tts_s": w["tts_infer"],
        "tts_cpu_s": c["tts_infer"],
        "tts_audio_s": tts_audio_s,
        "tts_rtf": w["tts_infer"] / tts_audio_s if tts_audio_s > 0 else None,
        "tts_share": w["tts_infer"] / total_wall if total_wall > 0 else None,
        "sr_s": sr_total,
        "sr_cpu_s": sr_cpu_total,
        "sr_rtf": sr_total / tts_audio_s if tts_audio_s > 0 else None,
        "sr_share": sr_total / total_wall if total_wall > 0 else None,
        "sr_forward_s": sr_forward,
        "sr_forward_share": sr_forward / total_wall if total_wall > 0 else None,
        "sr_windows": rec.count["sr_forward"],
        "sr_resample_s": sr_resample,
        "sr_resample_share": sr_resample / total_wall if total_wall > 0 else None,
        "sr_window_prep_s": sr_prep,
        "sr_window_prep_share": sr_prep / total_wall if total_wall > 0 else None,
        "sr_glue_s": sr_glue,
        "sr_glue_share": sr_glue / total_wall if total_wall > 0 else None,
        "other_s": other,
        "other_share": other / total_wall if total_wall > 0 else None,
        "split_s": w["split_text"],
        "normalize_s": w["normalize"],
        "cut_short_warnings": n_warnings,
        "system": sysinfo,
    }
    return out


def measure_workload(tts, workload: Workload, seed: int, runs: int, verbose=True):
    tts._engine.language = workload.language
    tts.load_voice(workload.voice)
    # steady-state warmup: opens the voice, warms language G2P, SR weights/windows
    warm_text = "こんにちは、元気ですか。" if workload.language == "ja" else "Warming up."
    tts.generate(warm_text, seed=seed)

    runs_out = []
    for i in range(runs):
        sampler = SystemSampler()
        sampler.start()
        rec = RunRecorder()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Instrument(tts, rec):
                w0 = time.perf_counter()
                c0 = time.process_time()
                wav = tts.generate(workload.text, seed=seed)
                total_wall = time.perf_counter() - w0
                total_cpu = time.process_time() - c0
        sysinfo = sampler.stop_and_summary()
        audio_out_s = len(wav) / float(tts.sample_rate)
        n_warn = sum(
            1
            for x in caught
            if "audio stopped at the 30 s limit" in str(x.message)
        )
        run = summarize_run(rec, total_wall, total_cpu, audio_out_s, sysinfo, n_warn)
        run["run"] = i + 1
        runs_out.append(run)
        if verbose:
            print(
                f"  {workload.id:22s} run {i + 1}/{runs}: wall={total_wall:6.2f}s "
                f"audio={audio_out_s:5.2f}s RTF={run['rtf']:.3f} "
                f"TTS={run['tts_share'] * 100:4.1f}% SR={run['sr_share'] * 100:4.1f}% "
                f"cores={run['avg_cores']:.2f}",
                flush=True,
            )
    return runs_out


MEDIAN_KEYS = [
    "wall_s", "cpu_s", "avg_cores", "audio_s", "rtf", "realtime_x", "sentences",
    "tts_s", "tts_cpu_s", "tts_audio_s", "tts_rtf", "tts_share",
    "sr_s", "sr_cpu_s", "sr_rtf", "sr_share",
    "sr_forward_s", "sr_forward_share", "sr_windows",
    "sr_resample_s", "sr_resample_share", "sr_window_prep_s", "sr_window_prep_share",
    "sr_glue_s", "sr_glue_share", "other_s", "other_share",
    "split_s", "normalize_s", "cut_short_warnings",
    "system_cpu_percent",
]
CAPTURE_KEYS = ["system_cpu_percent_avg", "obs_cpu_percent_avg", "battery_percent_min", "battery_percent_max"]


def median_of_runs(runs):
    out = {}
    for k in MEDIAN_KEYS:
        if k == "system_cpu_percent":
            vals = [
                r["system"]["system_cpu_percent_avg"]
                for r in runs
                if r["system"].get("system_cpu_percent_avg") is not None
            ]
        else:
            vals = [r.get(k) for r in runs if r.get(k) is not None]
        out[k] = statistics.median(vals) if vals else None
    for k in CAPTURE_KEYS:
        vals = [r["system"].get(k) for r in runs if r["system"].get(k) is not None]
        out[k] = statistics.median(vals) if vals else None
    return out


# ---------------------------------------------------------------------------
# SR tuning micro-matrix
# ---------------------------------------------------------------------------


def run_sr_tuning(tts, seed, seconds=6.0, repeats=3, verbose=True):
    """Isolate SR cost: window size / thread count / full-utterance one-shot.

    Uses a 6 s TTS utterance (24 kHz) and runs SR several ways, interleaving the
    variants across repeats so slow drift / noisy background load hits all of
    them equally. The streaming path is what VoiceTTS.generate() uses (80 ms
    core + 5 ms context each side).
    """
    import numpy as np
    import soxr
    from say48.sr import SpeechSR, StreamingSpeechSR

    tts._engine.language = "en"
    tts.load_voice("amelia")
    w24 = tts._engine.infer(
        "When the rain finally stopped after three long days in the valley, the children ran "
        "outside to check the river and the old wooden bridge.",
        speaker="amelia",
    )
    w24 = np.asarray(w24, dtype=np.float32).reshape(-1)
    crop = w24[: int(seconds * 24000)]
    input_s = len(crop) / 24000.0
    x16 = np.asarray(soxr.resample(crop, 24000, 16000, quality="HQ"), dtype=np.float32)

    default_threads = int(os.environ.get("OMP_NUM_THREADS") or (os.cpu_count() or 1))
    variants = [
        ("stream_default_80ms", "stream", 80, default_threads),
        ("stream_core_160ms", "stream", 160, default_threads),
        ("stream_core_320ms", "stream", 320, default_threads),
        ("stream_threads_4", "stream", 80, min(4, default_threads)),
        ("stream_threads_1", "stream", 80, 1),
        ("oneshot_full", "oneshot", 0, default_threads),
    ]
    raw = {name: [] for name, *_ in variants}

    for rep in range(repeats):
        for name, kind, core_ms, threads in variants:
            sr = SpeechSR()
            try:
                sr.set_threads(threads)
                if kind == "stream":
                    # 1 s of zeros exercises every window size and allocates scratch buffers.
                    warm = StreamingSpeechSR(model=sr, input_sr=24000, core_ms=core_ms)
                    warm.process(np.zeros(24000, dtype=np.float32))
                    warm.flush()
                    streamer = StreamingSpeechSR(model=sr, input_sr=24000, core_ms=core_ms)
                    p0 = time.perf_counter()
                    c0 = time.process_time()
                    for i in range(0, len(crop), 480):
                        streamer.process(crop[i : i + 480])
                    y = streamer.flush()
                else:
                    sr.set_window(0, 0)
                    sr.forward(np.zeros_like(x16))  # warm scratch buffers at full size
                    p0 = time.perf_counter()
                    c0 = time.process_time()
                    y = sr.forward(x16)
                wall = time.perf_counter() - p0
                cpu = time.process_time() - c0
                raw[name].append(
                    {
                        "wall_s": wall,
                        "cpu_s": cpu,
                        "avg_cores": cpu / wall if wall > 0 else 0.0,
                        "rtf": wall / input_s,
                        "output_audio_s": len(y) / 48000.0,
                    }
                )
            finally:
                # omp_set_num_threads is process-global; restore the default for later work
                try:
                    sr.set_threads(default_threads)
                except Exception:
                    pass
                sr.close()
            if verbose:
                last = raw[name][-1]
                print(
                    f"  tune rep {rep + 1}/{repeats} {name:20s}: "
                    f"wall={last['wall_s']:5.2f}s RTF={last['rtf']:.3f} "
                    f"cores={last['avg_cores']:.2f}",
                    flush=True,
                )

    out = {
        "input_audio_s": input_s,
        "default_threads": default_threads,
        "repeats": repeats,
        "variants": {},
    }
    for name, kind, core_ms, threads in variants:
        recs = raw[name]
        out["variants"][name] = {
            "kind": kind,
            "core_ms": core_ms if kind == "stream" else None,
            "threads": threads,
            "wall_s": statistics.median(r["wall_s"] for r in recs),
            "cpu_s": statistics.median(r["cpu_s"] for r in recs),
            "avg_cores": statistics.median(r["avg_cores"] for r in recs),
            "rtf": statistics.median(r["rtf"] for r in recs),
            "output_audio_s": statistics.median(r["output_audio_s"] for r in recs),
            "runs": recs,
        }
    return out


# ---------------------------------------------------------------------------
# Optional py-spy flame graph
# ---------------------------------------------------------------------------


def find_pyspy():
    exe = ROOT / ".venv" / "Scripts" / "py-spy.exe"
    if exe.is_file():
        return str(exe)
    return shutil.which("py-spy")


def run_flame(tts, workload, seed, expected_wall, results_dir: Path, stem, verbose=True):
    pyspy = find_pyspy()
    if not pyspy:
        print("  [flame] py-spy not found; skipping flame graph", flush=True)
        return None
    out_svg = results_dir / f"{stem}_flame.svg"
    if out_svg.exists():
        try:
            out_svg.unlink()
        except OSError:
            pass

    tts._engine.language = workload.language
    tts.load_voice(workload.voice)
    warm_text = "こんにちは、元気ですか。" if workload.language == "ja" else "Warming up."
    tts.generate(warm_text, seed=seed)

    error = []

    def work():
        try:
            for _ in range(2):
                tts.generate(workload.text, seed=seed)
        except BaseException as e:  # surface in main thread
            error.append(e)

    duration = max(2, int(round(float(expected_wall) * 2.0 - 0.5)))
    worker = threading.Thread(target=work, name="flame-workload", daemon=True)
    worker.start()
    proc = subprocess.run(
        [
            pyspy, "record", "-p", str(os.getpid()),
            "--format", "flamegraph", "-o", str(out_svg),
            "--nonblocking", "--rate", "100", "--duration", str(duration),
        ],
        capture_output=True,
        timeout=duration + 60,
    )
    worker.join(timeout=max(30.0, expected_wall * 4 + 30))
    stderr = (proc.stderr or b"").decode("utf-8", "replace")
    if error:
        print(f"  [flame] workload error: {error[0]}", flush=True)
    if proc.returncode != 0 or not out_svg.is_file():
        print(f"  [flame] py-spy failed (rc={proc.returncode}): {stderr.strip()[:400]}", flush=True)
        return None
    if verbose:
        print(f"  [flame] wrote {out_svg} ({out_svg.stat().st_size / 1024:.1f} KB)", flush=True)
    return {
        "path": str(out_svg),
        "svg_bytes": out_svg.stat().st_size,
        "workload": workload.id,
        "sample_duration_s": duration,
        "pyspy": pyspy,
    }


# ---------------------------------------------------------------------------
# Formatting / compare
# ---------------------------------------------------------------------------


def fmt(v, nd=2, pct=False):
    if v is None:
        return "-"
    if pct:
        return f"{v * 100:.1f}%"
    return f"{v:.{nd}f}"


def render_markdown(result):
    meta = result["meta"]
    env = meta["environment"]
    lines = []
    lines.append(f"# say48 TTS+SR benchmark - `{meta['label']}`")
    lines.append("")
    lines.append(f"- When: {meta['timestamp']}  ({meta['elapsed_s']:.1f}s total)")
    lines.append(
        f"- Condition: **{'AC plugged' if env.get('ac_plugged') else 'ON BATTERY' if env.get('ac_plugged') is False else 'power unknown'}**, "
        f"battery {env.get('battery_percent')}%, "
        f"**OBS {'RUNNING' if env.get('obs_running') else 'not detected'}**"
    )
    lines.append(
        f"- CPU: {env.get('cpu')} ({env.get('physical_cores')}C/{env.get('logical_cpus')}T), "
        f"power plan: {env.get('power_scheme')}, CPU freq idle sample: {env.get('cpu_freq')}"
    )
    lines.append(f"- Models: `{meta['models_dir']}`, seed={meta['seed']}, runs={meta['runs']}, SR path: `VoiceTTS.generate` (streaming 80 ms windows)")
    lines.append("")
    lines.append("## Workloads (median of timed runs)")
    lines.append("")
    header = (
        "| workload | sent | audio s | wall s | RTF | cores | TTS s | SR s | TTS% | SR% | SR fwd s | resamp s | winprep s | glue s | other s | cut |"
    )
    lines.append(header)
    lines.append("|" + "---|" * 16)
    for w in result["workloads"]:
        m = w["median"]
        lines.append(
            f"| `{w['id']}` | {m['sentences']:.0f} | {m['audio_s']:.2f} | {m['wall_s']:.2f} | "
            f"{m['rtf']:.3f} | {m['avg_cores']:.2f} | {m['tts_s']:.2f} | {m['sr_s']:.2f} | "
            f"{fmt(m['tts_share'], pct=True)} | {fmt(m['sr_share'], pct=True)} | "
            f"{m['sr_forward_s']:.2f} | {m['sr_resample_s']:.3f} | {m['sr_window_prep_s']:.2f} | "
            f"{m['sr_glue_s']:.2f} | {m['other_s']:.2f} | {m['cut_short_warnings']:.0f} |"
        )
    lines.append("")
    lines.append(
        "Legend: `TTS` = NeuTTS native `infer()` per sentence; `SR` = whole StreamingSpeechSR stage "
        "(resample + window prep + native SR forward + Python glue); `SR fwd` = inside native "
        "SpeechSR.forward (C/AVX2/OpenMP); `winprep` = `_run_window` minus native forward "
        "(concatenating context/core/pending windows); `glue` = `process`/`flush` concatenations minus "
        "resample and windows; `other` = gaps + final concatenate/normalize + Python wrapper overhead. "
        "Shares/seconds are medians of per-run values; totals can differ by rounding."
    )
    lines.append("")
    lines.append("### Where the wall time went (workload averages / shares)")
    lines.append("")
    lines.append("| workload | system CPU% | OBS CPU% | battery % | TTS RTF (24k only) | SR RTF | total realtime x |")
    lines.append("|---|---|---|---|---|---|---|")
    for w in result["workloads"]:
        m = w["median"]
        lines.append(
            f"| `{w['id']}` | {fmt(m.get('system_cpu_percent'), 1)} | {fmt(m.get('obs_cpu_percent_avg'), 1)} | "
            f"{fmt(m.get('battery_percent_max'), 0)} | {fmt(m['tts_rtf'], 3)} | {fmt(m['sr_rtf'], 3)} | "
            f"{fmt(m['realtime_x'], 2)} |"
        )
    lines.append("")
    if result.get("tuning"):
        t = result["tuning"]
        lines.append(
            f"## SR-only tuning matrix ({t['input_audio_s']:.1f}s excerpt, median of "
            f"{t.get('repeats', 1)} interleaved runs, default threads={t['default_threads']})"
        )
        lines.append("")
        lines.append("| SR variant | wall s | RTF | cores | speed vs default |")
        lines.append("|---|---|---|---|---|")
        base = t["variants"].get("stream_default_80ms", {}).get("wall_s")
        for name, v in t["variants"].items():
            speed = f"{base / v['wall_s']:.2f}x" if base and v["wall_s"] else "-"
            lines.append(
                f"| `{name}` | {v['wall_s']:.3f} | {v['rtf']:.3f} | {v['avg_cores']:.2f} | {speed} |"
            )
        lines.append("")
    if result.get("flame"):
        lines.append(f"- Flame graph: `{result['flame']['path']}` (workload `{result['flame']['workload']}`)")
        lines.append("")
    if env.get("notes"):
        lines.append("Notes: " + env["notes"])
        lines.append("")
    return "\n".join(lines)


def compare_results(path_a, path_b):
    a = json.loads(Path(path_a).read_text(encoding="utf-8"))
    b = json.loads(Path(path_b).read_text(encoding="utf-8"))
    ma, mb = a["meta"], b["meta"]
    ea, eb = ma["environment"], mb["environment"]
    print(f"A: {ma['label']}  ({ma['timestamp']})  AC={ea.get('ac_plugged')} OBS={ea.get('obs_running')}")
    print(f"B: {mb['label']}  ({mb['timestamp']})  AC={eb.get('ac_plugged')} OBS={eb.get('obs_running')}")
    print()
    print("| workload | wall A | wall B | wall delta% | RTF A | RTF B | TTS delta% | SR delta% | SR-fwd delta% | resamp delta% | winprep delta% | glue delta% | cores A->B |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    keys = [("wall_s", "wall"), ("rtf", "rtf"), ("tts_s", "tts"), ("sr_s", "sr"),
            ("sr_forward_s", "sr_fwd"), ("sr_resample_s", "resamp"),
            ("sr_window_prep_s", "winprep"), ("sr_glue_s", "glue")]

    wa = {w["id"]: w for w in a["workloads"]}
    wb = {w["id"]: w for w in b["workloads"]}

    def pct(x, y):
        if x in (None, 0) or y is None:
            return "-"
        return f"{(y - x) / x * 100:+.1f}%"

    for wid in wa:
        if wid not in wb:
            continue
        x, y = wa[wid]["median"], wb[wid]["median"]
        sr_delta = pct(x["sr_s"], y["sr_s"])
        fwd_delta = pct(x["sr_forward_s"], y["sr_forward_s"])
        rs_delta = pct(x["sr_resample_s"], y["sr_resample_s"])
        wp_delta = pct(x["sr_window_prep_s"], y["sr_window_prep_s"])
        gl_delta = pct(x["sr_glue_s"], y["sr_glue_s"])
        print(
            f"| `{wid}` | {x['wall_s']:.2f} | {y['wall_s']:.2f} | {pct(x['wall_s'], y['wall_s'])} | "
            f"{x['rtf']:.3f} | {y['rtf']:.3f} | {pct(x['tts_s'], y['tts_s'])} | {sr_delta} | "
            f"{fwd_delta} | {rs_delta} | {wp_delta} | {gl_delta} | {x['avg_cores']:.2f}->{y['avg_cores']:.2f} |"
        )
    print()
    ta, tb = a.get("tuning", {}).get("variants", {}), b.get("tuning", {}).get("variants", {})
    if ta and tb:
        print("### SR tuning matrix")
        print("| variant | A wall | B wall | delta% | A RTF | B RTF | A cores | B cores |")
        print("|---|---|---|---|---|---|---|---|")
        for name in ta:
            if name not in tb:
                continue
            x, y = ta[name], tb[name]
            print(
                f"| `{name}` | {x['wall_s']:.2f} | {y['wall_s']:.2f} | {pct(x['wall_s'], y['wall_s'])} | "
                f"{x['rtf']:.3f} | {y['rtf']:.3f} | {x['avg_cores']:.2f} | {y['avg_cores']:.2f} |"
            )
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def default_label(env):
    if env.get("ac_plugged") is False:
        state = "battery"
    elif env.get("ac_plugged") is True:
        state = "plugged"
    else:
        state = "power_unknown"
    return state + ("_obs" if env.get("obs_running") else "_no_obs")


def run_benchmark(args):
    import say48

    models_dir = Path(args.models_dir).resolve()
    if not models_dir.is_dir():
        raise SystemExit(f"models dir not found: {models_dir}")

    results_dir = Path(args.out_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    env = snapshot_environment()
    label = args.label or default_label(env)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{stamp}_{label}"

    print(f"say48 TTS+SR benchmark  label={label}")
    print(
        f"condition: AC plugged={env['ac_plugged']} battery={env['battery_percent']}% "
        f"OBS running={env['obs_running']} power plan={env['power_scheme']}"
    )
    print(
        f"cpu: {env['cpu']}  {env['physical_cores']}C/{env['logical_cpus']}T  "
        f"models={models_dir}  seed={args.seed}  runs={args.runs}",
        flush=True,
    )
    if env["obs_running"]:
        print("OBS processes: " + ", ".join(f"{p['name']} (pid {p['pid']})" for p in env["obs_processes"]), flush=True)

    w0 = time.perf_counter()
    tts = say48.VoiceTTS(
        "amelia",
        language="en",
        seed=args.seed,
        super_resolve=True,
        models_dir=str(models_dir),
    )
    load_s = time.perf_counter() - w0
    print(f"engine+SR load: {load_s:.2f}s")
    try:
        # global warmup of both models
        tts.generate("Warming up.", seed=args.seed)
        print("warmup done\n")

        workloads_out = []
        from say48.text import split_sentences

        for spec in WORKLOADS:
            if args.workloads and spec.id not in args.workloads:
                continue
            print(f"== {spec.id}: {spec.note}")
            runs = measure_workload(tts, spec, args.seed, args.runs)
            med = median_of_runs(runs)
            workloads_out.append(
                {
                    "id": spec.id,
                    "language": spec.language,
                    "voice": spec.voice,
                    "note": spec.note,
                    "text": spec.text,
                    "sentences_expected": len(split_sentences(spec.text)),
                    "median": med,
                    "runs": runs,
                }
            )
            print()

        tuning = None
        if not args.no_tuning:
            print("== SR-only tuning matrix")
            tuning = run_sr_tuning(
                tts,
                args.seed,
                repeats=args.tuning_runs or min(args.runs, 3),
            )
            print()

        flame = None
        if args.flame:
            flame_spec = next((w for w in WORKLOADS if w.id == args.flame_workload), None)
            if flame_spec is None:
                raise SystemExit(f"unknown --flame-workload {args.flame_workload!r}")
            match = next((w for w in workloads_out if w["id"] == flame_spec.id), None)
            expected = match["median"]["wall_s"] if match else 4.0
            print(f"== flame graph ({flame_spec.id})")
            flame = run_flame(tts, flame_spec, args.seed, expected, results_dir, stem)
            print()
    finally:
        try:
            tts.close()
        except Exception:
            pass

    result = {
        "meta": {
            "label": label,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_s": time.time() - started,
            "models_dir": str(models_dir),
            "seed": args.seed,
            "runs": args.runs,
            "engine_load_s": load_s,
            "environment": env,
        },
        "workloads": workloads_out,
        "tuning": tuning,
        "flame": flame,
    }
    json_path = results_dir / f"{stem}.json"
    md_path = results_dir / f"{stem}.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown(result)
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nSaved: {json_path}")
    print(f"Saved: {md_path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Benchmark say48 TTS + SpeechSR with phase breakdown.")
    p.add_argument("--label", help="condition label, e.g. plugged_no_obs / unplugged_obs (default: auto)")
    p.add_argument("--models-dir", default=str(ROOT / "model_bundle"), help="folder with NeuTTS GGUF + japanese/")
    p.add_argument("--runs", type=int, default=3, help="timed repetitions per workload (default: 3)")
    p.add_argument("--seed", type=int, default=1234, help="fixed TTS seed (default: 1234)")
    p.add_argument("--out-dir", default=str(ROOT / "bench" / "results"))
    p.add_argument("--no-tuning", action="store_true", help="skip the SR-only window/thread tuning matrix")
    p.add_argument("--tuning-runs", type=int, default=None, help="interleaved repeats for SR tuning matrix (default: min(--runs, 3))")
    p.add_argument("--flame", action="store_true", help="also record a py-spy flame graph SVG (adds ~2 extra workload passes)")
    p.add_argument("--flame-workload", default="mixed_latin_long_en", help="workload used for the flame graph")
    p.add_argument("--workloads", nargs="*", help="optional subset of workload ids")
    p.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), help="compare two saved benchmark JSONs and exit")
    args = p.parse_args(argv)

    if args.compare:
        compare_results(*args.compare)
        return
    run_benchmark(args)


if __name__ == "__main__":
    main()
