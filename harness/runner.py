#!/usr/bin/env python3
"""Run ONE engine process under tools/mem-guard.py and write one result directory for it.

    runner.py --engine <llama-completion or llama-server> --out-root <dir> --label <name> \
        [--env KEY=VALUE ...] [--guard-footprint-gib 100] [--guard-displaced-gib 16] [--guard-interval-s 5] \
        [--timeout-s N] [--server] [--pid-file F] -- <engine args...>

Order of events, and why:
1. The engine is spawned held: `/bin/sh -c 'read go && exec "$@" </dev/null'` (stdin = a pipe) in its own session. `exec` keeps the
   pid, so the pid the guard is given IS the engine's pid, and nothing runs before the guard watches it.
2. mem-guard.py --pid <that pid> starts with explicit GUARD_* thresholds; the runner waits for its `armed:`
   line (it is observing the pid) before releasing the engine. No `armed:` line -> the held child is closed
   unstarted and the run is `guard_not_armed`.
3. The runner then waits on both processes:
   engine exit 0 -> `completed`; engine exit != 0 -> `engine_failed`; guard exit 3 -> `guard_killed`
   (the guard stopped the engine); any other guard exit while the engine runs -> `guard_exited` (the engine
   is stopped, it must not run unguarded); SIGINT/SIGTERM -> `cancelled`; --timeout-s -> `timeout`.
4. Cleanup stops only processes this runner started, by the Popen handles it holds and only while
   poll() says they are still running: SIGTERM to the engine's own process group (its session), SIGKILL
   after a grace, then the guard (which exits by itself once the engine is gone).

The result directory holds: manifest.json (command, env overrides, engine + dylib SHA-256, thresholds),
engine.stdout, engine.stderr, guard.log, result.json (status, exits, pids, times, output SHA-256).
Runner exit: 0 completed, 1 engine_failed, 3 guard_killed, 4 guard_not_armed / guard_exited / guard_hung,
124 timeout, 130 cancelled, 2 usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MEM_GUARD = REPO / "tools" / "mem-guard.py"

EXIT = {"completed": 0, "engine_failed": 1, "guard_killed": 3, "guard_not_armed": 4, "guard_exited": 4,
        "guard_hung": 4, "timeout": 124, "cancelled": 130, "stopped_on_request": 0}

# the held child reads the release word from its stdin (the hold pipe), then execs the engine with stdin from /dev/null
HOLD_SCRIPT = 'IFS= read -r go && [ "$go" = go ] && exec "$@" </dev/null; exit 125'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def engine_identity(engine: Path) -> dict:
    """The executable and every dylib beside it: the fork links its own libraries from the build dir."""
    libs = sorted(p for p in engine.parent.glob("*.dylib") if p.is_file() and not p.is_symlink())
    return {"engine": str(engine), "engine_sha256": sha256_file(engine),
            "dylibs_sha256": {p.name: sha256_file(p) for p in libs}}


class Cancelled(Exception):
    pass


class Runner:
    def __init__(self, *, engine: Path, engine_args: list[str], out_dir: Path, env_overrides: dict[str, str],
                 guard_env: dict[str, str], guard_cmd: list[str], arm_timeout_s: float, guard_exit_timeout_s: float,
                 kill_grace_s: float, timeout_s: float | None, poll_s: float = 0.05,
                 pid_file: Path | None = None, server: bool = False) -> None:
        self.engine = engine
        self.engine_args = engine_args
        self.out_dir = out_dir
        self.env_overrides = env_overrides
        self.guard_env = guard_env
        self.guard_cmd = guard_cmd
        self.arm_timeout_s = arm_timeout_s
        self.guard_exit_timeout_s = guard_exit_timeout_s
        self.kill_grace_s = kill_grace_s
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.pid_file = pid_file
        self.server = server   # a server runs until asked to stop: SIGINT/SIGTERM is then the normal end
        self.engine_proc: subprocess.Popen | None = None
        self.guard_proc: subprocess.Popen | None = None
        self.cancel_signal: int | None = None
        self.events: list[str] = []

    # --- helpers -------------------------------------------------------------------------------------------
    def note(self, msg: str) -> None:
        self.events.append(f"{time.monotonic():.3f} {msg}")

    def _check_cancel(self) -> None:
        if self.cancel_signal is not None:
            raise Cancelled(signal.Signals(self.cancel_signal).name)

    def stop_engine(self) -> None:
        p = self.engine_proc
        if p is None or p.poll() is not None:
            return
        # the engine leads its own session (start_new_session), so its group is its pid; signal it only while
        # Popen says the child is unreaped, so the pid cannot have been reused
        self._signal_engine(signal.SIGTERM)
        try:
            p.wait(timeout=self.kill_grace_s)
        except subprocess.TimeoutExpired:
            if p.poll() is None:
                self._signal_engine(signal.SIGKILL)
                p.wait()

    def _signal_engine(self, sig: int) -> None:
        p = self.engine_proc
        name = signal.Signals(sig).name
        try:
            os.killpg(p.pid, sig)
            self.note(f"{name} engine group {p.pid}")
        except ProcessLookupError:
            pass
        except PermissionError:
            # macOS answers EPERM for a group whose only member is an unreaped zombie: signal the pid itself
            # (still unreaped, so still ours); a zombie ignores it and the wait reaps it
            try:
                os.kill(p.pid, sig)
                self.note(f"{name} engine pid {p.pid} (group refused)")
            except (ProcessLookupError, PermissionError):
                pass

    def sweep_engine_group(self) -> None:
        """After the engine itself is gone (a guard kill signals only its pid), stop anything left in its session.

        The group id is the engine's pid; a pid is not reused while a process group of that id still has members,
        so a group that still answers here holds only the engine's own descendants.
        """
        p = self.engine_proc
        if p is None or p.poll() is None:
            return
        try:
            os.killpg(p.pid, 0)
        except (ProcessLookupError, PermissionError):
            return
        try:
            os.killpg(p.pid, signal.SIGKILL)
            self.note(f"SIGKILL leftover members of engine group {p.pid}")
        except (ProcessLookupError, PermissionError):
            pass

    def stop_guard(self) -> bool:
        """Wait for the guard to exit by itself; returns True if it had to be signalled (it hung)."""
        g = self.guard_proc
        if g is None or g.poll() is not None:
            return False
        try:
            g.wait(timeout=self.guard_exit_timeout_s)   # it exits 0 by itself once the engine pid is gone
            return False
        except subprocess.TimeoutExpired:
            pass
        g.terminate()
        self.note(f"SIGTERM guard {g.pid}")
        try:
            g.wait(timeout=self.kill_grace_s)
        except subprocess.TimeoutExpired:
            g.kill()
            self.note(f"SIGKILL guard {g.pid}")
            g.wait()
        return True

    # --- the run -------------------------------------------------------------------------------------------
    def run(self) -> dict:
        out = self.out_dir
        guard_log = out / "guard.log"
        env = dict(os.environ, **self.env_overrides)
        r_fd, w_fd = os.pipe()
        started = datetime.now(timezone.utc).isoformat()
        t0 = time.monotonic()
        status = None
        guard_rc = engine_rc = None
        released = False
        guard_err = open(out / "guard.stderr", "wb")
        try:
            with open(out / "engine.stdout", "wb") as so, open(out / "engine.stderr", "wb") as se:
                self.engine_proc = subprocess.Popen(
                    ["/bin/sh", "-c", HOLD_SCRIPT, "sh", str(self.engine), *self.engine_args],
                    stdin=r_fd, stdout=so, stderr=se, env=env, start_new_session=True)
            os.close(r_fd)
            r_fd = -1
            self.note(f"engine spawned held, pid {self.engine_proc.pid}")
            if self.pid_file is not None:
                self.pid_file.write_text(f"{self.engine_proc.pid}\n")

            self.guard_proc = subprocess.Popen(
                [*self.guard_cmd, "--pid", str(self.engine_proc.pid), "--label", "runner",
                 "--log", str(guard_log)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=guard_err,
                env=dict(os.environ, **self.guard_env))
            self.note(f"guard started, pid {self.guard_proc.pid}")

            deadline = time.monotonic() + self.arm_timeout_s
            while True:
                self._check_cancel()
                if guard_log.exists() and " armed: " in guard_log.read_text(errors="replace"):
                    break
                if self.guard_proc.poll() is not None or time.monotonic() > deadline:
                    status = "guard_not_armed"
                    break
                time.sleep(self.poll_s)
            if status is None:
                os.write(w_fd, b"go\n")
                released = True
                self.note("guard armed; engine released")
            os.close(w_fd)
            w_fd = -1

            while status is None:
                self._check_cancel()
                if self.timeout_s is not None and time.monotonic() - t0 > self.timeout_s:
                    status = "timeout"
                    break
                engine_rc = self.engine_proc.poll()
                guard_rc = self.guard_proc.poll()
                if engine_rc is not None:
                    # a guard kill ends the engine too: let the guard report it before calling it a failure
                    if engine_rc != 0:
                        try:
                            guard_rc = self.guard_proc.wait(timeout=self.guard_exit_timeout_s)
                        except subprocess.TimeoutExpired:
                            guard_rc = None
                    status = "guard_killed" if guard_rc == 3 else ("completed" if engine_rc == 0 else "engine_failed")
                    break
                if guard_rc is not None:
                    status = "guard_killed" if guard_rc == 3 else "guard_exited"
                    break
                time.sleep(self.poll_s)
        except Cancelled as c:
            status = "stopped_on_request" if self.server and released else "cancelled"
            self.note(f"cancelled by {c}")
        finally:
            for fd in (r_fd, w_fd):
                if fd >= 0:
                    os.close(fd)
            self.stop_engine()
            self.sweep_engine_group()
            if self.stop_guard() and status == "completed":
                status = "guard_hung"
            guard_err.close()
            if self.pid_file is not None:
                self.pid_file.write_text("")
        engine_rc = self.engine_proc.returncode if self.engine_proc else None
        guard_rc = self.guard_proc.returncode if self.guard_proc else None
        if status is None:
            status = "cancelled"
        return {
            "status": status, "exit": EXIT[status], "engine_released": released,
            "engine_pid": self.engine_proc.pid if self.engine_proc else None,
            "engine_returncode": engine_rc,
            "guard_pid": self.guard_proc.pid if self.guard_proc else None, "guard_returncode": guard_rc,
            "started_utc": started, "wall_s": round(time.monotonic() - t0, 3), "events": self.events,
        }


RE_GUARD_SAMPLE = re.compile(r"footprint ([0-9.]+) rss ([0-9.]+) compressor ([0-9.]+) swap ([0-9.]+)")


def guard_summary(text: str) -> dict:
    """Peak footprint / rss / compressor and swap growth over the guard's own samples (GiB)."""
    rows = [tuple(float(x) for x in m.groups()) for m in (RE_GUARD_SAMPLE.search(l) for l in text.splitlines()) if m]
    if not rows:
        return {"samples": 0}
    return {"samples": len(rows), "peak_footprint_gib": max(r[0] for r in rows), "peak_rss_gib": max(r[1] for r in rows),
            "compressor_first_gib": rows[0][2], "peak_compressor_gib": max(r[2] for r in rows),
            "swap_first_gib": rows[0][3], "peak_swap_gib": max(r[3] for r in rows),
            "swap_delta_gib": round(max(r[3] for r in rows) - rows[0][3], 2),
            "killed": "KILLING" in text}


def parse_env(pairs: list[str]) -> dict[str, str]:
    env = {}
    for p in pairs:
        k, sep, v = p.partition("=")
        if not sep or not k or not k.replace("_", "").isalnum():
            raise SystemExit(f"--env expects KEY=VALUE, got {p!r}")
        env[k] = v
    return env


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        if any(a in ("-h", "--help") for a in argv):
            argv = [*argv, "--"]
        else:
            print("runner: engine arguments go after -- (see --help)", file=sys.stderr)
            return 2
    i = argv.index("--")
    own, engine_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(
        prog="runner.py", formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__,
        epilog="example:\n  runner.py --engine $ENGINE_SRC/build/bin/llama-completion --out-root $OUT/runs --label ref \\\n"
               "    --env LLAMA_MOE_CACHE_DIRECT_IO=1 -- -m $MODEL_DIR/<shard 00001>.gguf -no-cnv -p 'Hello' -n 16")
    ap.add_argument("--engine", type=Path, required=True, help="the engine executable (llama-completion, llama-server)")
    ap.add_argument("--expect-engine-sha256", default="", help="refuse to run a different executable")
    ap.add_argument("--out-root", type=Path, required=True, help="a <UTC stamp>-<label> directory is created here")
    ap.add_argument("--label", required=True, help="run name: letters, digits, - _ . only")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the engine, repeatable")
    ap.add_argument("--guard-footprint-gib", type=float, default=100.0, help="kill above this phys_footprint (GiB)")
    ap.add_argument("--guard-displaced-gib", type=float, default=16.0,
                    help="kill above this compressor + swap used beyond the arm-time floor (GiB, system-wide)")
    ap.add_argument("--guard-interval-s", type=float, default=5.0, help="guard sample interval")
    ap.add_argument("--guard-breaches", type=int, default=2, help="consecutive over-limit samples before the kill")
    ap.add_argument("--guard-kill-grace-s", type=float, default=10.0, help="SIGTERM -> SIGKILL grace for the guard")
    ap.add_argument("--guard-python", default=sys.executable, help="interpreter that runs the guard")
    ap.add_argument("--guard-script", type=Path, default=MEM_GUARD, help="path to mem-guard.py")
    ap.add_argument("--arm-timeout-s", type=float, default=20.0, help="give up if the guard has not armed by then")
    ap.add_argument("--kill-grace-s", type=float, default=10.0, help="SIGTERM -> SIGKILL grace for the engine")
    ap.add_argument("--timeout-s", type=float, default=None, help="stop the engine after this many seconds")
    ap.add_argument("--pid-file", type=Path, default=None, help="write the engine pid here; emptied when it ends")
    ap.add_argument("--server", action="store_true", help="SIGINT/SIGTERM is the normal end (status stopped_on_request)")
    args = ap.parse_args(own)
    if not engine_args:
        print("runner: no engine arguments", file=sys.stderr)
        return 2
    if not args.guard_script.is_file():
        print(f"runner: guard script not found: {args.guard_script}", file=sys.stderr)
        return 2
    if not args.engine.is_file() or not os.access(args.engine, os.X_OK):
        print(f"runner: not an executable: {args.engine}", file=sys.stderr)
        return 2
    if not all(c.isalnum() or c in "-_." for c in args.label):
        print("runner: --label may hold only letters, digits, - _ .", file=sys.stderr)
        return 2
    if args.guard_footprint_gib <= 0 or args.guard_displaced_gib <= 0 or args.guard_interval_s <= 0:
        print("runner: guard thresholds must be > 0", file=sys.stderr)
        return 2

    identity = engine_identity(args.engine)
    if args.expect_engine_sha256 and identity["engine_sha256"] != args.expect_engine_sha256:
        print(f"runner: engine sha256 {identity['engine_sha256']} != expected {args.expect_engine_sha256}",
              file=sys.stderr)
        return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out_dir = args.out_root / f"{stamp}-{args.label}"
    out_dir.mkdir(parents=True, exist_ok=False)

    guard_env = {"GUARD_MAX_FOOTPRINT_GIB": f"{args.guard_footprint_gib:g}",
                 "GUARD_MAX_DISPLACED_GIB": f"{args.guard_displaced_gib:g}",
                 "GUARD_INTERVAL_S": f"{args.guard_interval_s:g}",
                 "GUARD_BREACHES": str(args.guard_breaches),
                 "GUARD_KILL_GRACE_S": f"{args.guard_kill_grace_s:g}",
                 "GUARD_LOG_EVERY": "1"}
    env = parse_env(args.env)
    manifest = {"label": args.label, "argv": [str(args.engine), *engine_args],
                "env_overrides": env, "guard_env": guard_env, "guard": str(args.guard_script), "cwd": os.getcwd(),
                **identity}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    runner = Runner(engine=args.engine, engine_args=engine_args, out_dir=out_dir, env_overrides=env,
                    guard_env=guard_env, guard_cmd=[args.guard_python, "-I", str(args.guard_script)],
                    arm_timeout_s=args.arm_timeout_s,
                    guard_exit_timeout_s=max(4 * args.guard_interval_s, 2.0) + args.guard_kill_grace_s,
                    kill_grace_s=args.kill_grace_s, timeout_s=args.timeout_s, pid_file=args.pid_file,
                    server=args.server)

    def on_signal(signum, _frame):
        runner.cancel_signal = signum
    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}

    try:
        result = runner.run()
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    gl = out_dir / "guard.log"
    result["guard_summary"] = guard_summary(gl.read_text(errors="replace")) if gl.exists() else {"samples": 0}
    for name in ("engine.stdout", "engine.stderr"):
        p = out_dir / name
        result[f"{name.replace('.', '_')}_sha256"] = sha256_file(p) if p.exists() else None
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"dir": str(out_dir), "status": result["status"], "exit": result["exit"]}))
    return result["exit"]


if __name__ == "__main__":
    sys.exit(main())
