"""Client for say48d; starts the daemon on first use.

Usage:
    .venv\\Scripts\\python.exe say48ctl.py say BO "Hello there."
    .venv\\Scripts\\python.exe say48ctl.py say BO "Hello there." --play
    .venv\\Scripts\\python.exe say48ctl.py status
    .venv\\Scripts\\python.exe say48ctl.py stop
"""

import argparse
import os
import subprocess
import sys
import time
from multiprocessing.connection import Client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPE = r"\\.\pipe\say48d"
DAEMON = os.path.join(ROOT, "apps", "say48d.py")
LOG = os.path.join(ROOT, "say48d.log")


def try_connect():
    try:
        return Client(PIPE, family="AF_PIPE")
    except (FileNotFoundError, OSError):
        return None


def ensure_daemon(wait_s=120):
    conn = try_connect()
    if conn:
        return conn
    creationflags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    with open(LOG, "a", encoding="utf-8") as log:
        subprocess.Popen(
            [sys.executable, DAEMON],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            creationflags=creationflags,
        )
    t0 = time.time()
    while time.time() - t0 < wait_s:
        conn = try_connect()
        if conn:
            return conn
        time.sleep(0.25)
    raise SystemExit(f"say48d did not start in {wait_s}s; see {LOG}")


def main():
    parser = argparse.ArgumentParser(description="Client for the say48d runtime.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("say", help="speak text (writes a 48 kHz wav)")
    p.add_argument("speaker")
    p.add_argument("text")
    p.add_argument("--out", default=None)
    p.add_argument("--play", action="store_true")
    p.add_argument("--no-sr", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--bundle", default=None, help=".ttsrx bundle: its voice is used (models are the daemon's)")

    p = sub.add_parser("sr", help="super-resolve an existing wav through the daemon")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--play", action="store_true")

    sub.add_parser("status", help="show the daemon's state")
    sub.add_parser("stop", help="stop the daemon")

    args = parser.parse_args()

    req = {"cmd": args.cmd}
    if args.cmd == "say":
        req.update({
            "speaker": args.speaker,
            "text": args.text,
            "out": args.out,
            "play": args.play,
            "no_sr": args.no_sr,
            "seed": args.seed,
        })
        if args.bundle:
            from say48 import resolve_bundle

            paths = resolve_bundle(args.bundle)
            req.update({
                "voice_file": paths["voice_file"],
                "voice_transcript": paths["voice_transcript"],
                "language": paths["language"],
            })
    elif args.cmd == "sr":
        req.update({"in": args.inp, "out": args.out, "play": args.play})

    conn = ensure_daemon()
    t0 = time.perf_counter()
    for attempt in (1, 2):
        try:
            conn.send(req)
            reply = conn.recv()
            break
        except (EOFError, BrokenPipeError, ConnectionResetError):
            conn.close()
            if attempt == 2:
                raise SystemExit("lost the connection to say48d twice; see say48d.log")
            conn = ensure_daemon()  # the previous daemon may have been shutting down
    round_trip = time.perf_counter() - t0
    conn.close()

    if not reply.get("ok"):
        raise SystemExit(f"error ({reply.get('stage', 'daemon')}): {reply.get('error')}")

    if args.cmd == "say":
        played = reply["audio_s"] if args.play else 0.0
        warm = round_trip - reply["tts_s"] - reply["sr_s"] - played
        first = f", first audio {reply['first_s']:.3f} s" if reply.get("first_s") else ""
        print(
            f"[say48d] {reply['audio_s']:.2f} s audio -> {reply['out']}\n"
            f"          tts {reply['tts_s']:.3f} s, sr {reply['sr_s']:.3f} s, "
            f"round trip {round_trip:.3f} s (overhead {warm:.3f} s{first})"
        )
    else:
        for k, v in reply.items():
            if k != "ok":
                print(f"{k:>12}: {v}")
    if args.cmd == "stop":
        # wait until the pipe is gone, so the next call cannot hit a dying daemon
        t0 = time.time()
        while try_connect() and time.time() - t0 < 15:
            time.sleep(0.1)


if __name__ == "__main__":
    main()
