# Plan: optimized local TTS + SR runtime ("say48 runtime")

Goal: one command / one local server that speaks text in a cloned voice through
SpeechSR to 48 kHz, with bundled models, minimal RAM, and AVX2 (x86-64 Windows)
kernels. Target: total RTF <= 0.2 (5x realtime) with unchanged output quality.

## Non-goals (now)

- Rewriting the NeuTTS engine (gated: Phase 5, only if the numbers justify it).
- Quantising below q8 (quality risk, and TTS is not the bottleneck).
- VNNI-specific kernels (AVX2 only), macOS/Linux support.

## Baseline (measured)

| item | value |
|---|---|
| NeuTTS Mini 1 TTS RTF (CPU) | 0.082-0.085 (12x realtime) |
| SpeechSR-48k offline RTF (torch, CPU) | 0.49-0.56 (1.8-2.1x realtime) |
| SpeechSR-48k streaming 80/5/5 ms | ~0.57 (1.8x realtime) |
| Streaming context needed | 2 ms (float64 parity 222 dB) |
| Peak RSS, TTS stage | ~307 MB |
| Peak RSS, SR stage (19.7 s audio) | ~1.58 GB |
| Startup per stage (wall - inference) | TTS ~1.6 s, SR ~4.7 s |
| Realtime `--play` pipeline | works, playback-bound |

Measured by `bench/measure.py` (self-reported peak working set, since
cross-process memory queries are unreliable in this environment).

## Targets

| metric | now | target |
|---|---|---|
| end-to-end RTF | ~0.55-0.65 | <= 0.2 |
| warm request overhead | 4-6 s | < 100 ms |
| peak RAM (all stages) | ~0.5-0.8 GB (torch dominates) | <= 150 MB |
| streaming latency (first audio) | ~85-115 ms | <= 100 ms |
| output quality | - | bit-exact (Phases 1-3), >= 80 dB SNR vs torch (Phase 4) |

## Phase 0 - measurement harness (0.5 day)

- `bench/measure.py` (runs inside each venv via a thin wrapper): RTF, first-audio
  latency, peak RSS (`psutil`), per stage, for 1 s / 5 s / 20 s clips.
- Fixed corpus: existing test wavs + generated sentence mixes.
- Results saved as JSON + a markdown table, so every later phase has a before/after.

Acceptance: numbers reproduce our earlier RTF results within ~10%.

## Phase 1 - bundle format (DONE)

Single archive with the `.ttsrx` extension (`say48.ttsrx`) and `manifest.json`:

```
manifest.json      {format/version, created, mode, components, sha256 per file, licences}
voices/            BO.mtv + transcript
sr/                G_100000.pth + config.json
models/            (embed mode only) neutts-backbone-q8_0.gguf, neutts-decoder-q8_0.gguf
```

- One tool: `tools/ttsrx.py make|inspect|verify` (stdlib only).
- Default is reference mode: the GGUF files are recorded by HF repo + revision +
  sha256 and read from the HF cache (~1.7 MB bundle); `make --embed` stores them
  (~67 MB) for portability.
- `say48.py ... --bundle say48.ttsrx` resolves the bundle (embedded entries are
  extracted to a content-addressed cache) and passes explicit paths to the stages.

Acceptance (passed): reference and embedded bundles produce bit-identical wavs
to the plain pipeline with the same seed (max diff 0.0), and `verify` checks all
hashes plus the HF cache references.

## Phase 2 - persistent runtime (DONE)

- `say48d.py`: named-pipe server (`\\.\pipe\say48d`, `multiprocessing.connection`,
  stdlib only) owning two long-lived workers, one per venv, loaded once.
- `neuTTS_Mini\tts_worker.py` and `HierSpeechpp_SpeechSR\sr_worker.py`: JSON-line
  workers (model loaded once, library logs on stderr, one seed per job, sentences
  split inside the worker, `.mtv` voices cached by (file, transcript)).
- `say48ctl.py`: client; auto-starts the daemon detached on first use, retries
  once if it races a shutdown, `status` / `stop` commands.

Measured: warm request **overhead 17-20 ms** (target < 100 ms); round trips
0.59-0.80 s for ~1 s of audio (TTS ~0.15 s + SR ~0.5 s). Bundle voices work
(`--bundle`, models are whatever the daemon loaded).

## Phase 3 - overlap pipeline (DONE)

- The TTS worker emits each sentence as a part wav as soon as it is made
  (`stream_parts`); the daemon feeds each part into an SR session
  (`sr_start` / `sr_part` / `sr_end`) that runs the validated overlap-save
  streamer continuously across sentence boundaries, so SR of sentence n runs
  while sentence n+1 is still being synthesized.
- A daemon-wide lock keeps sessions single-request; a new `sr` command
  super-resolves an existing wav through the daemon.
- Playback happens inside the SR worker as parts arrive (20 ms slices).

Measured (3-sentence paragraph, 12.8 s audio): TTS 1.29 s + SR 9.18 s, but
round trip **9.77 s** (0.7 s overlapped), first audio after **0.58 s**
(0.34 s for a short sentence). Warm overhead 17-20 ms.
Quality: daemon streaming SR vs offline full-file SR with the same resampler:
**SNR 49.6 dB** (float32 noise level). TTS output is reproducible in the daemon
(149 dB between calls with the same seed). Note: `run_speechsr.py` resamples
with torchaudio's kaiser window while the streaming path uses soxr, so the two
CLI paths differ by ~24 dB SNR - both are valid resamplers, not a defect.

## Phase 4 - SpeechSR in C + AVX2 (DONE, first pass)

`sr_native/` (CMake + MSVC): `src/sr.c` (model, conv1d, SnakeBeta, alias-free
up/down, x3 interpolation, windowed driver), `src/main.c` (WAV I/O, CLI),
`tools/export_speechsr.py` (weights), `tools/parity_speechsr.py` (stage parity).

- Runtime weights: `sr_native/weights/speechsr_f32.bin` (0.5 MB) + text manifest.
- AVX2 kernels, OpenMP over time tiles (8 threads), cache-tiled convs with
  4-channel register blocking, AVX2 sin polynomial for SnakeBeta.
- The model really has 3 AMP blocks (kernels 3/7/11) averaged, not one.
- Internal overlap-save driver (core 4096, ctx 512) keeps memory bounded.

Results (19 s of speech, CPU, 8 threads):

| | RTF | speed | peak RSS |
|---|---|---|---|
| torch offline | 0.49 | 2.0x | 1586 MB |
| C single window | **0.181** | 5.5x | 878 MB |
| C streaming (4096/512) | **0.244** | 4.1x | **24 MB** |
| torch streaming (80/5/5) | 0.57 | 1.8x | 1586 MB |

Parity: worst stage **119.7 dB** SNR vs torch (target >= 80), measured per stage
(pre, interp, res0-2, post_act, post_conv, out).

Speedup vs torch is ~2.7x (single window), just under the 3x target. Cache-tiled
register-blocked convs, OpenMP over tiles, AVX2 sin, and polyphase FIRs are all
in; the remaining cost is split between convs and activations.
The daemon now uses the native backend through ctypes
(`sr_native_backend.py`, `NativeSR` / `NativeStreamingSR`, numpy + soxr only):
SR time for 7.9 s audio dropped from 5.1 s (torch) to 2.4 s, and the SR worker
no longer imports torch.
`sr_native\\build\\Release\\sr_native.dll` is built by the `sr_shared` target.

## Phase 5 - TTS engine (gated, optional)

Only if after Phase 4 the TTS is the bottleneck and batching matters. Decision
criteria: TTS RTF > 50% of total, or a need for multi-sentence batching.
The `neutts` engine has no batch API, so batching requires an own engine.

## Risks

| risk | mitigation |
|---|---|
| MSVC-only toolchain (no clang-cl/ninja) | CMake + MSVC generator; AVX2 intrinsics are supported |
| weight_norm key names in checkpoint | export resolves g/v first, parity test catches mistakes |
| numerical drift in FIR/interp | per-layer parity harness before benchmarking |
| gated weights / licence limits | local bundles only, manifest records licences, no redistribution |
| realtime glitches on shared CPU | bounded queues, thread priority, smaller playback buffer |
| no batching without an engine rewrite | accepted; overlap covers the latency need |

## Open questions (defaults proposed)

1. Bundle: reference HF cache by default, `--embed` to copy? (default: reference)
2. Keep the one-shot CLI as primary UX, or make the daemon primary? (default: CLI
   stays, daemon auto-starts behind it)
3. Parity bar for the SR port: 80 dB enough, or must it be perceptually
   identical? (default: 80 dB + listening check)
4. Scope: NeuTTS + SpeechSR only, or also FastWave in the bundle? (default: only
   NeuTTS + SpeechSR)

## Milestones

| milestone | deliverable | effort |
|---|---|---|
| M0 | measurement harness, baseline table | 0.5 day |
| M1 | bundle format + tools + bit-identical run | 1-2 days |
| M2 | daemon + client, warm requests | 2-3 days |
| M3 | overlapped pipeline | 1-2 days |
| M4 | C/AVX2 SpeechSR with parity + bench | 1-2 weeks |
| M5 | decision on the TTS engine | - |
