"""Measure the say48 stages: wall time, inference RTF and peak RSS.

Stdlib only. Results are printed as a table and appended to bench/results.jsonl.

Examples:
    .venv\\Scripts\\python.exe bench\\measure.py --stage tts --speaker BO --text "Hello there."
    .venv\\Scripts\\python.exe bench\\measure.py --stage sr --input C:\\Users\\arjun\\Downloads\\upv.wav
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = os.path.join(ROOT, "bench", "run_and_report.py")
TTS_PY = os.path.join(ROOT, "apps", "neutts", ".venv", "Scripts", "python.exe")
TTS_STAGE = os.path.join(ROOT, "apps", "neutts", "tts_stage.py")
SR_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
SR_STAGE = os.path.join(ROOT, "apps", "speechsr_torch", "run_speechsr.py")
RESULTS = os.path.join(ROOT, "bench", "results.jsonl")


def run(cmd):
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    out = []
    for line in proc.stdout:
        out.append(line)
        sys.stderr.write(line)  # stream the stage log
    proc.wait()
    wall = time.perf_counter() - t0
    log = "".join(out)
    peak = None
    for line in log.splitlines():
        if line.startswith("[rss]") and "peak_wset_mb=?" not in line:
            peak = float(line.split("peak_wset_mb=")[1])
    return wall, peak, log, proc.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["tts", "sr"], required=True)
    parser.add_argument("--speaker", default="BO")
    parser.add_argument("--text", default="Hello there.")
    parser.add_argument("--input", default=r"C:\Users\arjun\Downloads\upv.wav")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    rows = []
    for rep in range(args.repeats):
        with tempfile.TemporaryDirectory() as tmp:
            if args.stage == "tts":
                out_wav = os.path.join(tmp, "out.wav")
                cmd = [TTS_PY, REPORT, TTS_STAGE, "--speaker", args.speaker, "--text", args.text, "--out", out_wav]
            else:
                out_wav = os.path.join(tmp, "out_48k.wav")
                cmd = [SR_PY, REPORT, SR_STAGE, "--input_speech", args.input, "--output_path", out_wav]

            wall, peak, log, rc = run(cmd)
            if rc != 0:
                raise SystemExit(f"stage failed (rc {rc})")

            if args.stage == "tts":
                m = re.search(r"(\d+\.\d+) s audio in (\d+\.\d+) s", log)
            else:
                m = re.search(r"inference\s+:\s+(\d+\.\d+) s", log)
                m_rtf = re.search(r"RTF\s+:\s+(\d+\.\d+)", log)
            if not m:
                raise SystemExit("could not parse stage output")
            if args.stage == "tts":
                audio_s, infer_s = float(m.group(1)), float(m.group(2))
            else:
                audio_s, infer_s = float(re.search(r"input\s+:\s+(\d+\.\d+) s", log).group(1)), float(m.group(1))

            row = {
                "stage": args.stage,
                "rep": rep,
                "audio_s": round(audio_s, 3),
                "infer_s": round(infer_s, 3),
                "wall_s": round(wall, 3),
                "startup_s": round(wall - infer_s, 3),
                "rtf": round(infer_s / audio_s, 4),
                "speed_x": round(audio_s / infer_s, 2),
                "peak_rss_mb": round(peak, 1) if peak else None,
            }
            rows.append(row)

    header = ("stage", "rep", "audio_s", "infer_s", "wall_s", "startup_s", "rtf", "speed_x", "peak_rss_mb")
    print(f"\n{header[0]:<6}{header[1]:>4}{header[2]:>9}{header[3]:>9}{header[4]:>8}{header[5]:>10}{header[6]:>8}{header[7]:>9}{header[8]:>12}")
    with open(RESULTS, "a", encoding="utf-8") as f:
        for r in rows:
            print(
                f"{r['stage']:<6}{r['rep']:>4}{r['audio_s']:>9}{r['infer_s']:>9}{r['wall_s']:>8}"
                f"{r['startup_s']:>10}{r['rtf']:>8}{r['speed_x']:>8}x{r['peak_rss_mb']:>11} MB"
            )
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
