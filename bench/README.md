# TTS + SpeechSR performance benchmark

`tts_sr_bench.py` times the real `VoiceTTS.generate()` path (the same path as
the CLI): sentence split -> NeuTTS inference per sentence -> `StreamingSpeechSR`
(soxr 24k→16k resample, 80 ms overlap-save windows, native C/AVX2/OpenMP
forward) -> normalize. It also records AC/battery state, OBS processes, system
CPU, process CPU time (all threads), per-phase wall time, and an optional
py-spy flame graph.

## Run a condition

```powershell
# 1) baseline on AC, OBS closed
.venv\Scripts\python.exe bench\tts_sr_bench.py --label plugged_no_obs --runs 3

# 2) unplug the laptop, start OBS recording, then:
.venv\Scripts\python.exe bench\tts_sr_bench.py --label unplugged_obs --runs 3 --flame

# 3) compare A -> B (negative Δ% = faster than baseline)
.venv\Scripts\python.exe bench\tts_sr_bench.py --compare bench\results\<plugged>.json bench\results\<unplugged_obs>.json
```

Results are written to `bench/results/` as `<timestamp>_<label>.json`,
`<timestamp>_<label>.md`, and (with `--flame`) `<stem>_flame.svg`.

## What it measures

Workloads (all through `VoiceTTS.generate`, with SR enabled):

| id | what it stresses |
|---|---|
| `short_en` | 8-word baseline |
| `long_en_single` | 44-word sentence with no sentence break inside (one huge SR stream) |
| `long_en_multi` | same length split into 4 sentences (sentence-splitting + 100 ms gaps) |
| `mixed_latin_long_en` | one 71-word sentence mixing English/Spanish/German/French/Italian/Portuguese |
| `mixed_cjk_long_en` | one sentence mixing English + Japanese + Chinese + Korean, `language="en"` |
| `mixed_cjk_long_ja` | same mixed CJK sentence, `language="ja"` (Japanese G2P, much longer output) |

Per run, `SR` is broken down into:

- **SR fwd**: inside `SpeechSR.forward` — the native C/AVX2/OpenMP kernel.
- **resamp**: soxr 24 kHz → 16 kHz resampling.
- **winprep**: Python concatenation of context/core/pending per 80 ms window
  (`_run_window` minus native forward).
- **glue**: `process`/`flush` list/array concatenation outside resample/windows.
- **TTS**: native `NativeMiniEngine.infer()` per sentence (backbone + decoder).
- **other**: text split, gap insertion, final concatenate, normalize.

Each workload's table uses the median of `--runs` timed repetitions; the JSON
keeps every raw run plus CPU/memory/battery/OBS samples.

The SR-only tuning matrix uses a 6 s excerpt and interleaves variants across
repeats: default 80 ms streaming, 160/320 ms windows, 4 threads, 1 thread, and
one-shot full-utterance SR. This separates native SR cost from windowing /
OpenMP thread scaling under the same machine condition.

## Flame graph

`--flame` runs py-spy (`--nonblocking`, 100 Hz) on a second pass of
`--flame-workload` (default `mixed_latin_long_en`) in a worker thread and writes
an SVG. Open the SVG in a browser; width is sample share, frames show
Python-level lines (`VoiceTTS.generate`, `NativeMiniEngine.infer`,
`StreamingSpeechSR._run_window`, `SpeechSR.forward`). Requires `py-spy`
available as `.venv\Scripts\py-spy.exe` or on PATH.

## Tips

- Keep the same apps/windows open for baseline and test; close unrelated heavy
  work so OBS/unplugging is the main difference.
- `--runs 3` takes a few minutes; `--runs 1 --no-tuning` is a quick smoke test.
- If the machine changes to AC halfway through a run, `plugged_all_samples` in
  the JSON will be false.
