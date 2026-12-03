"""The runner guards the exact engine pid, propagates every exit, and stops only what it started.

These run the real tools/mem-guard.py (macOS) against small /bin/sh stand-ins for the engine.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="mem-guard samples macOS process telemetry")

GUARD_ENV = {"GUARD_MAX_FOOTPRINT_GIB": "8", "GUARD_MAX_DISPLACED_GIB": "1000", "GUARD_INTERVAL_S": "0.1",
             "GUARD_BREACHES": "2", "GUARD_KILL_GRACE_S": "1", "GUARD_LOG_EVERY": "1"}
GUARD_CMD = [sys.executable, "-I", str(runner.MEM_GUARD)]


def engine(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "fake-engine"
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(0o755)
    return p


def make(tmp_path: Path, exe: Path, *, guard_cmd=None, guard_env=None, timeout_s=None, args=None) -> runner.Runner:
    out = tmp_path / "run"
    out.mkdir()
    return runner.Runner(engine=exe, engine_args=args or ["x"], out_dir=out, env_overrides={"FAKE_ENV": "1"},
                         guard_env=guard_env or GUARD_ENV, guard_cmd=guard_cmd or GUARD_CMD, arm_timeout_s=10,
                         guard_exit_timeout_s=3, kill_grace_s=1, timeout_s=timeout_s, poll_s=0.02)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still answers kill(0); ask ps for its state
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


def test_completed_run_guards_the_engine_pid_before_release(tmp_path):
    exe = engine(tmp_path, 'echo "out $1 $FAKE_ENV"; echo err >&2; exit 0')
    r = make(tmp_path, exe)
    res = r.run()
    assert res["status"] == "completed" and res["exit"] == 0 and res["engine_released"]
    assert res["engine_returncode"] == 0 and res["guard_returncode"] == 0
    guard_log = (tmp_path / "run" / "guard.log").read_text()
    assert f"pid {res['engine_pid']}] armed:" in guard_log      # the guard watched the engine's own pid
    assert "watched pid ended" in guard_log
    assert (tmp_path / "run" / "engine.stdout").read_text() == "out x 1\n"
    assert (tmp_path / "run" / "engine.stderr").read_text() == "err\n"
    i_rel = next(i for i, e in enumerate(res["events"]) if "released" in e)
    i_guard = next(i for i, e in enumerate(res["events"]) if "guard started" in e)
    assert i_guard < i_rel


def test_engine_failure_is_propagated(tmp_path):
    r = make(tmp_path, engine(tmp_path, "exit 7"))
    res = r.run()
    assert res["status"] == "engine_failed" and res["exit"] == 1 and res["engine_returncode"] == 7


def test_guard_kill_is_propagated(tmp_path):
    env = dict(GUARD_ENV, GUARD_MAX_FOOTPRINT_GIB="0.000001")   # any footprint breaches
    child_file = tmp_path / "child.pid"
    r = make(tmp_path, engine(tmp_path, f'sleep 30 & echo $! > "{child_file}"; wait'), guard_env=env)
    res = r.run()
    assert res["status"] == "guard_killed" and res["exit"] == 3 and res["guard_returncode"] == 3
    assert not alive(res["engine_pid"])
    # the guard signals only the engine pid; the runner sweeps what the engine left in its own session
    assert not alive(int(child_file.read_text()))
    assert "KILLING" in (tmp_path / "run" / "guard.log").read_text()


def test_guard_that_never_arms_leaves_the_engine_unstarted(tmp_path):
    marker = tmp_path / "ran"
    exe = engine(tmp_path, f'touch "{marker}"; sleep 30')
    r = make(tmp_path, exe, guard_cmd=["/bin/sh", "-c", "exit 2", "guard"])
    res = r.run()
    assert res["status"] == "guard_not_armed" and res["exit"] == 4 and not res["engine_released"]
    assert not marker.exists()
    assert not alive(res["engine_pid"])


def test_guard_exiting_early_stops_the_engine(tmp_path):
    fake_guard = tmp_path / "fake-guard"
    # writes the armed line where --log points, then leaves while the engine still runs
    fake_guard.write_text('#!/bin/sh\nwhile [ "$1" != "--log" ]; do shift; done\n'
                          'echo "t [x pid 1] armed: fake" > "$2"; sleep 0.3; exit 0\n')
    fake_guard.chmod(0o755)
    r = make(tmp_path, engine(tmp_path, "sleep 30"), guard_cmd=[str(fake_guard)])
    res = r.run()
    assert res["status"] == "guard_exited" and res["exit"] == 4
    assert not alive(res["engine_pid"])


def test_cancel_stops_the_engine_group_and_nothing_else(tmp_path):
    bystander = subprocess.Popen(["sleep", "30"])     # not started by the runner: must survive
    try:
        child_file = tmp_path / "child.pid"
        exe = engine(tmp_path, f'sleep 30 & echo $! > "{child_file}"; wait')
        r = make(tmp_path, exe)
        res_box = {}
        t = threading.Thread(target=lambda: res_box.setdefault("res", r.run()))
        t.start()
        deadline = time.time() + 10
        while not child_file.exists() and time.time() < deadline:
            time.sleep(0.02)
        assert child_file.exists()
        time.sleep(0.1)
        grandchild = int(child_file.read_text())
        r.cancel_signal = signal.SIGINT
        t.join(15)
        res = res_box["res"]
        assert res["status"] == "cancelled" and res["exit"] == 130
        assert not alive(res["engine_pid"]) and not alive(grandchild)
        assert alive(bystander.pid)
        assert res["guard_returncode"] == 0              # the guard saw its pid end and exited by itself
    finally:
        bystander.kill()
        bystander.wait()


def test_timeout_stops_the_engine(tmp_path):
    r = make(tmp_path, engine(tmp_path, "sleep 30"), timeout_s=0.5)
    res = r.run()
    assert res["status"] == "timeout" and res["exit"] == 124 and not alive(res["engine_pid"])


def test_stop_engine_never_signals_a_reaped_child(tmp_path):
    r = make(tmp_path, engine(tmp_path, "exit 0"))
    res = r.run()
    assert res["status"] == "completed"
    r.stop_engine()      # the child is reaped: nothing is signalled, so a reused pid is safe
    assert not any("SIGTERM engine" in e or "SIGKILL engine" in e for e in r.events)


def test_main_writes_one_result_dir_with_identity(tmp_path):
    exe = engine(tmp_path, 'echo hi; exit 0')
    root = tmp_path / "root"
    rc = runner.main(["--engine", str(exe), "--out-root", str(root), "--label", "unit", "--guard-interval-s", "0.1",
                      "--guard-footprint-gib", "8", "--guard-displaced-gib", "1000", "--env", "A=1", "--", "arg"])
    assert rc == 0
    (d,) = list(root.iterdir())
    manifest = json.loads((d / "manifest.json").read_text())
    result = json.loads((d / "result.json").read_text())
    assert manifest["engine_sha256"] == runner.sha256_file(exe)
    assert manifest["guard_env"]["GUARD_MAX_FOOTPRINT_GIB"] == "8"
    assert manifest["env_overrides"] == {"A": "1"} and manifest["argv"][-1] == "arg"
    assert result["status"] == "completed" and result["engine_stdout_sha256"]


def test_main_refuses_a_different_engine_hash_and_bad_input(tmp_path):
    exe = engine(tmp_path, "exit 0")
    base = ["--engine", str(exe), "--out-root", str(tmp_path / "r"), "--label", "u"]
    assert runner.main([*base, "--expect-engine-sha256", "0" * 64, "--", "a"]) == 2
    assert runner.main([*base, "a"]) == 2                          # no --
    assert runner.main(["--engine", str(exe), "--out-root", str(tmp_path / "r"), "--label", "a/b", "--", "a"]) == 2
    assert not (tmp_path / "r").exists()
    with pytest.raises(SystemExit):
        runner.parse_env(["NOEQUALS"])


def test_pid_file_holds_the_engine_pid_while_it_runs_and_is_emptied(tmp_path):
    pid_file = tmp_path / "run.pid"
    seen = tmp_path / "seen"
    exe = engine(tmp_path, f'cat "{pid_file}" > "{seen}"; echo $$ >> "{seen}"; exit 0')
    r = make(tmp_path, exe)
    r.pid_file = pid_file
    res = r.run()
    a, b = seen.read_text().split()
    assert a == b == str(res["engine_pid"])
    assert pid_file.read_text() == ""


def test_server_stop_request_is_a_normal_end(tmp_path):
    r = make(tmp_path, engine(tmp_path, "sleep 30"))
    r.server = True
    t = threading.Thread(target=lambda: setattr(r, "res", r.run()))
    t.start()
    deadline = time.time() + 10
    while not any("released" in e for e in r.events) and time.time() < deadline:
        time.sleep(0.02)
    r.cancel_signal = signal.SIGTERM
    t.join(15)
    assert r.res["status"] == "stopped_on_request" and r.res["exit"] == 0


def test_guard_summary_reads_peaks_and_swap_growth():
    text = ("x footprint 1.0 rss 0.5 compressor 2.0 swap 0.4 (floor 0.4)\n"
            "x footprint 9.5 rss 9.0 compressor 3.0 swap 0.9 (floor 0.4)\n")
    g = runner.guard_summary(text)
    assert g["peak_footprint_gib"] == 9.5 and g["peak_compressor_gib"] == 3.0 and g["swap_delta_gib"] == 0.5
