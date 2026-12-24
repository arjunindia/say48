"""say48d: local server that keeps the TTS and SR models warm.

Listens on the Windows named pipe \\\\.\\pipe\\say48d. Started automatically by
say48ctl on first use, or run it yourself. Stdlib only.

It owns two long-lived workers (one per venv) and serializes jobs through them,
so a request costs only inference time, not model loading.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from multiprocessing.connection import Listener

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TTS_PY = os.path.join(ROOT, "apps", "neutts", ".venv", "Scripts", "python.exe")
TTS_WORKER = os.path.join(ROOT, "apps", "neutts", "tts_worker.py")
SR_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
SR_WORKER = os.path.join(ROOT, "apps", "speechsr_torch", "sr_worker.py")
PIPE = r"\\.\pipe\say48d"
TMP_PARENT = r"C:\Users\arjun\AppData\Local\Temp\opencode"


class Worker:
    """A long-lived stage process speaking JSON lines over stdin/stdout."""

    def __init__(self, name, cmd):
        self.name = name
        self.cmd = cmd
        self.lock = threading.Lock()
        self.proc = None
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(
            self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        line = self.proc.stdout.readline()
        msg = json.loads(line) if line.strip() else {}
        if not msg.get("ready"):
            raise RuntimeError(f"{self.name} worker failed to start")

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def call(self, job):
        with self.lock:
            if not self.alive():
                self._start()
            self.proc.stdin.write(json.dumps(job) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} worker died")
            return json.loads(line)

    def call_stream(self, job):
        """Send one job and yield its replies until one is marked done (or fails)."""
        with self.lock:
            if not self.alive():
                self._start()
            self.proc.stdin.write(json.dumps(job) + "\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"{self.name} worker died")
                msg = json.loads(line)
                yield msg
                if msg.get("done") or not msg.get("ok", True):
                    return

    def stop(self):
        with self.lock:
            if self.alive():
                try:
                    self.proc.stdin.write('{"cmd": "stop"}\n')
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
                except Exception:
                    self.proc.kill()


def handle(conn, state):
    try:
        req = conn.recv()
        cmd = req.get("cmd")

        if cmd == "say":
            with state["say_lock"]:  # SR sessions span several messages
                state["requests"] += 1
                t0 = time.perf_counter()
                tmp = tempfile.mkdtemp(dir=TMP_PARENT if os.path.isdir(TMP_PARENT) else None)
                try:
                    out = req.get("out") or f"{req['speaker']}_48k.wav"
                    common = {
                        "speaker": req["speaker"],
                        "text": req["text"],
                        "seed": req.get("seed"),
                        "voice_file": req.get("voice_file"),
                        "voice_transcript": req.get("voice_transcript"),
                        "language": req.get("language"),
                    }

                    if req.get("no_sr"):
                        r1 = state["tts"].call({**common, "out": out, "stream_parts": False})
                        if not r1.get("ok"):
                            conn.send({"ok": False, "stage": "tts", "error": r1.get("error")})
                            return
                        conn.send({
                            "ok": True, "out": out, "audio_s": r1["seconds"],
                            "tts_s": r1["infer_s"], "sr_s": 0.0, "first_s": None,
                            "parts": 0, "total_s": time.perf_counter() - t0,
                        })
                        return

                    t_sr_start = time.perf_counter()
                    r = state["sr"].call({"cmd": "sr_start", "out": out, "play": req.get("play", False)})
                    if not r.get("ok"):
                        conn.send({"ok": False, "stage": "sr", "error": r.get("error")})
                        return

                    tts_s, parts = 0.0, 0
                    for msg in state["tts"].call_stream({**common, "stream_parts": True, "part_dir": tmp}):
                        if msg.get("done"):
                            tts_s = msg["infer_s"]
                            break
                        if not msg.get("ok"):
                            conn.send({"ok": False, "stage": "tts", "error": msg.get("error")})
                            return
                        parts += 1
                        r = state["sr"].call({"cmd": "sr_part", "in": msg["out"]})
                        if not r.get("ok"):
                            conn.send({"ok": False, "stage": "sr", "error": r.get("error")})
                            return

                    r = state["sr"].call({"cmd": "sr_end"})
                    if not r.get("ok"):
                        conn.send({"ok": False, "stage": "sr", "error": r.get("error")})
                        return
                    first_s = None
                    if r.get("first_emit_s") is not None:
                        first_s = (t_sr_start - t0) + r["first_emit_s"]
                    conn.send({
                        "ok": True, "out": out, "audio_s": r["seconds"],
                        "tts_s": tts_s, "sr_s": r["infer_s"], "first_s": first_s,
                        "parts": parts, "total_s": time.perf_counter() - t0,
                    })
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)

        elif cmd == "sr":
            with state["say_lock"]:
                state["requests"] += 1
                t0 = time.perf_counter()
                out = req["out"]
                r = state["sr"].call({"cmd": "sr_start", "out": out, "play": req.get("play", False)})
                if not r.get("ok"):
                    conn.send({"ok": False, "stage": "sr", "error": r.get("error")})
                    return
                r = state["sr"].call({"cmd": "sr_part", "in": req["in"]})
                if not r.get("ok"):
                    conn.send({"ok": False, "stage": "sr", "error": r.get("error")})
                    return
                r = state["sr"].call({"cmd": "sr_end"})
                if not r.get("ok"):
                    conn.send({"ok": False, "stage": "sr", "error": r.get("error")})
                    return
                conn.send({
                    "ok": True, "out": out, "audio_s": r["seconds"], "sr_s": r["infer_s"],
                    "total_s": time.perf_counter() - t0,
                })

        elif cmd == "status":
            conn.send({
                "ok": True,
                "pid": os.getpid(),
                "uptime_s": round(time.time() - state["start"], 1),
                "requests": state["requests"],
                "tts_alive": state["tts"].alive(),
                "sr_alive": state["sr"].alive(),
            })

        elif cmd == "stop":
            conn.send({"ok": True})
            state["stop"].set()
            state["listener"].close()

        else:
            conn.send({"ok": False, "error": f"unknown command {cmd!r}"})
    except Exception as e:
        try:
            conn.send({"ok": False, "error": f"{type(e).__name__}: {e}"})
        except Exception:
            pass
    finally:
        conn.close()


def main():
    print(f"[say48d] starting workers ...", flush=True)
    state = {
        "tts": Worker("tts", [TTS_PY, TTS_WORKER]),
        "sr": Worker("sr", [SR_PY, SR_WORKER]),
        "stop": threading.Event(),
        "say_lock": threading.Lock(),
        "start": time.time(),
        "requests": 0,
        "listener": None,
    }
    listener = Listener(PIPE, family="AF_PIPE")
    state["listener"] = listener
    print(f"[say48d] ready on {PIPE} (pid {os.getpid()})", flush=True)

    try:
        while not state["stop"].is_set():
            try:
                conn = listener.accept()
            except OSError:
                break
            threading.Thread(target=handle, args=(conn, state), daemon=True).start()
    finally:
        state["tts"].stop()
        state["sr"].stop()
        print("[say48d] stopped", flush=True)


if __name__ == "__main__":
    main()
