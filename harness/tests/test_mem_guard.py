"""tools/mem-guard.py: the guard that stops a model server before it starves the machine.

The decision is pure (`breach_reason`); the kill is proven on a real child process, and so is the
guard's exit when the watched pid ends on its own.
"""
import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
GUARD = REPO / "tools" / "mem-guard.py"

_spec = importlib.util.spec_from_file_location("mem_guard", GUARD)
mem_guard = importlib.util.module_from_spec(_spec)
sys.modules["mem_guard"] = mem_guard
_spec.loader.exec_module(mem_guard)

GIB = mem_guard.GIB
LIM = mem_guard.Limits(max_displaced=16 * GIB, max_footprint=104 * GIB, breaches=2)
darwin_only = pytest.mark.skipif(sys.platform != "darwin", reason="Darwin sysctls + libproc")


def _sample(**kw):
    base = dict(footprint=72 * GIB, resident=70 * GIB, compressor=2 * GIB, swap_used=0, level=55)
    base.update(kw)
    return mem_guard.Sample(**base)


def test_a_healthy_large_process_is_not_a_breach():
    assert mem_guard.breach_reason(_sample(), LIM) is None


def test_heavy_compression_and_swap_is_a_breach_even_at_a_calm_pressure_level():
    # a process that pushed the machine far past the displaced ceiling while the pressure level still reads calm
    reason = mem_guard.breach_reason(_sample(compressor=36 * GIB, swap_used=3 * GIB, level=73), LIM)
    assert reason and "displaced" in reason


def test_displaced_counts_compressor_plus_swap_together():
    assert mem_guard.breach_reason(_sample(compressor=9 * GIB, swap_used=6 * GIB), LIM) is None
    assert mem_guard.breach_reason(_sample(compressor=9 * GIB, swap_used=7 * GIB), LIM)


def test_footprint_ceiling_fires_on_its_own():
    reason = mem_guard.breach_reason(_sample(footprint=104 * GIB), LIM)
    assert reason and "footprint" in reason


def test_memorystatus_level_never_decides():
    # The pressure level is logged for calibration only; it must neither mask nor cause a kill.
    assert mem_guard.breach_reason(_sample(level=1), LIM) is None


def test_refuses_to_watch_itself_or_init():
    assert mem_guard.main(["--pid", "1"]) == 2
    assert mem_guard.main(["--pid", str(os.getpid())]) == 2


@darwin_only
def test_probe_reads_a_real_process():
    s = mem_guard.Probe(os.getpid()).sample()
    assert s.resident > 0 and s.footprint > 0 and 0 <= s.level <= 100


def _run_guard(pid, log, **env):
    full = {**os.environ, "GUARD_INTERVAL_S": "0.1", "GUARD_KILL_GRACE_S": "3", **env}
    return subprocess.run([sys.executable, str(GUARD), "--pid", str(pid), "--label", "t", "--log", str(log)],
                          env=full, timeout=30)


@darwin_only
def test_guard_kills_a_process_over_its_ceiling(tmp_path):
    victim = subprocess.Popen(["sleep", "60"])
    try:
        log = tmp_path / "g.log"
        rc = _run_guard(victim.pid, log, GUARD_MAX_FOOTPRINT_GIB="0").returncode
        assert rc == 3
        assert victim.wait(timeout=10) != 0
        text = log.read_text()
        assert "BREACH 1/2" in text and "BREACH 2/2" in text and "KILLING" in text
    finally:
        victim.kill()


@darwin_only
def test_guard_exits_clean_when_the_server_ends_by_itself(tmp_path):
    victim = subprocess.Popen(["sleep", "1"])
    log = tmp_path / "g.log"
    t0 = time.monotonic()
    proc = subprocess.Popen([sys.executable, str(GUARD), "--pid", str(victim.pid), "--log", str(log)],
                            env={**os.environ, "GUARD_INTERVAL_S": "0.1", "GUARD_MAX_DISPLACED_GIB": "100000",
                                 "GUARD_MAX_FOOTPRINT_GIB": "100000"})
    victim.wait(timeout=10)
    assert proc.wait(timeout=10) == 0
    assert time.monotonic() - t0 < 10
    assert "KILLING" not in log.read_text()


def test_bad_env_is_refused_not_defaulted(tmp_path):
    victim = subprocess.Popen(["sleep", "5"])
    try:
        r = _run_guard(victim.pid, tmp_path / "g.log", GUARD_MAX_DISPLACED_GIB="lots")
        assert r.returncode not in (0, 3)
        assert victim.poll() is None
    finally:
        victim.kill()


# ---------------------------------------------------------------------------------------------------
# --follow: the guard re-resolves the engine child of the :PORT listener every sample, so a lazily
# respawned engine is not left unguarded after a kill.
# ---------------------------------------------------------------------------------------------------
class _Script:
    """Drives Follower with scripted seams: `resolved` is the resolve() answer per tick, `samples` the
    Sample (or ProcessLookupError) per pid per call; the run stops after the script is exhausted."""

    def __init__(self, resolved, samples=None, default=None, max_kills=3, window=3600.0):
        self.resolved = list(resolved)
        self.samples = {k: list(v) for k, v in (samples or {}).items()}
        self.default = default or _sample(footprint=1 * GIB, compressor=0)
        self.killed, self.lines, self.t = [], [], 0.0
        self.f = mem_guard.Follower(
            resolve=self._resolve, sample=self._sample, kill=self.killed.append, wait=self._wait,
            log=self.lines.append, lim=LIM, interval=5.0, log_every=1000, max_kills=max_kills,
            kill_window_s=window, clock=lambda: self.t)

    def _resolve(self):
        v = self.resolved.pop(0) if self.resolved else None
        if isinstance(v, Exception):
            raise v
        return v

    def _sample(self, pid):
        q = self.samples.get(pid)
        s = q.pop(0) if q else self.default
        if isinstance(s, Exception):
            raise s
        return s

    def _wait(self, seconds):
        self.t += seconds
        return not self.resolved           # stop when the script ran out

    def run(self):
        return self.f.run()


BAD = _sample(footprint=200 * GIB)


def test_follow_rearms_on_the_respawned_pid():
    sc = _Script([100, 100, 200, 200])
    assert sc.run() == 0
    text = "\n".join(sc.lines)
    assert "armed on pid 100" in text and "re-armed on pid 200" in text
    assert not sc.killed


def test_follow_waits_after_the_watched_pid_ends_and_rearms():
    gone = ProcessLookupError(3, "gone")
    sc = _Script([100, 100, None, None, 300], samples={100: [_sample(), gone]})
    assert sc.run() == 0
    text = "\n".join(sc.lines)
    assert "pid 100 ended; waiting for a respawn" in text and "re-armed on pid 300" in text


def test_follow_breach_kills_then_waits_for_the_respawn_instead_of_exiting():
    sc = _Script([100, 100, 100, None, 400, 400], samples={100: [BAD, BAD]})
    assert sc.run() == 0                    # only the scripted stop ends it
    assert sc.killed == [100]
    text = "\n".join(sc.lines)
    assert "KILLING pid 100" in text and "kill 1/3; waiting for a respawn" in text
    assert "re-armed on pid 400" in text


def test_follow_does_not_rearm_onto_a_pid_that_survived_the_kill():
    # The resolver keeps answering 100 after we "killed" it (it survived SIGKILL): do not guard/kill it again.
    sc = _Script([100, 100, 100, 100, 100], samples={100: [BAD, BAD]})
    assert sc.run() == 0
    assert sc.killed == [100]


def test_follow_streak_resets_on_a_new_pid():
    # One breach on the old pid then a respawn: the new pid starts at 0/2, so a single breach is not a kill.
    sc = _Script([100, 200, 200], samples={100: [BAD], 200: [BAD, _sample()]})
    assert sc.run() == 0
    assert not sc.killed


def test_follow_max_kills_exits_4_with_a_loud_line():
    sc = _Script([1, 1, 2, 2, 3, 3, 4, 4], samples={p: [BAD, BAD] for p in (1, 2, 3, 4)}, max_kills=3)
    assert sc.run() == 4
    assert sc.killed == [1, 2, 3]
    assert any("KILL LOOP" in line and "3 kills" in line for line in sc.lines)


def test_follow_kills_outside_the_window_do_not_count():
    sc = _Script([1, 1, 2, 2, 3, 3], samples={p: [BAD, BAD] for p in (1, 2, 3)}, max_kills=2, window=1.0)
    # interval 5 s > window 1 s: every earlier kill has aged out by the next one
    assert sc.run() == 0
    assert sc.killed == [1, 2, 3]


def test_follow_survives_a_resolver_error():
    sc = _Script([100, OSError("libproc"), 100, 100])
    assert sc.run() == 0
    assert any("resolve failed" in line for line in sc.lines)
    assert not sc.killed


def test_follow_usage_is_validated():
    assert mem_guard.main(["--follow", "--port", "19999"]) == 2                     # no --child-match
    assert mem_guard.main(["--follow", "--child-match", "x"]) == 2                  # no port
    assert mem_guard.main(["--follow", "--port", "99999", "--child-match", "x"]) == 2
    assert mem_guard.main(["--follow", "--port", "19999", "--child-match", "x", "--max-kills", "0"]) == 2
    assert mem_guard.main(["--follow", "--pid", "5", "--port", "19999", "--child-match", "x"]) == 2
    assert mem_guard.main([]) == 2                                                  # neither mode


_PARENT = r'''
import os, signal, socket, subprocess, sys, time
port_file, = sys.argv[1:]
s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(4)
kid = None
def spawn():
    global kid
    kid = subprocess.Popen(["sleep", "300"])
    tmp = port_file + ".tmp"
    open(tmp, "w").write(f"{s.getsockname()[1]} {kid.pid}\n"); os.replace(tmp, port_file)
def swap(*_):
    kid.kill(); kid.wait(); spawn()
signal.signal(signal.SIGUSR1, swap)
spawn()
while True:
    time.sleep(0.1)
    if kid.poll() is not None:          # the engine died (the guard killed it): respawn it, like a lazy front server
        time.sleep(0.3); spawn()
'''


def _start_parent(tmp_path):
    pf = tmp_path / "parent.txt"
    parent = subprocess.Popen([sys.executable, "-c", _PARENT, str(pf)])
    deadline = time.monotonic() + 10
    while not pf.exists():
        assert time.monotonic() < deadline and parent.poll() is None, "dummy parent did not start"
        time.sleep(0.05)
    return parent, pf


def _stop_parent_and_child(parent, pf):
    """Stop the dummy parent, then the child pid it last recorded (both started by this test)."""
    parent.kill()
    parent.wait()
    try:
        os.kill(_port_and_kid(pf)[1], signal.SIGKILL)
    except (ProcessLookupError, OSError, ValueError):
        pass


def _port_and_kid(pf):
    port, kid = pf.read_text().split()
    return int(port), int(kid)


def _wait_for(pred, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        v = pred()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError("timed out")


def _follow(port, log, *extra, **env):
    full = {**os.environ, "GUARD_INTERVAL_S": "0.1", "GUARD_KILL_GRACE_S": "3", **env}
    return subprocess.Popen([sys.executable, str(GUARD), "--follow", "--port", str(port), "--child-match", "/sleep",
                             "--label", "t", "--log", str(log), *extra], env=full)


@darwin_only
def test_resolver_finds_the_listeners_child_and_nothing_else(tmp_path):
    parent, pf = _start_parent(tmp_path)
    try:
        port, kid = _port_and_kid(pf)
        assert mem_guard.PortChildResolver(port, "/sleep").resolve() == kid
        assert mem_guard.PortChildResolver(port, "no-such-binary").resolve() is None
        s = subprocess.Popen(["sleep", "30"])        # a sleep that is NOT a child of the listener
        try:
            assert mem_guard.PortChildResolver(port, "/sleep").resolve() == kid
        finally:
            s.kill()
        probe_port = port + 1 if port < 65535 else port - 1
        assert mem_guard.PortChildResolver(probe_port, "/sleep").resolve() is None   # nobody listens there
    finally:
        _stop_parent_and_child(parent, pf)


@darwin_only
def test_follow_real_process_rearms_after_respawn_and_stops_on_sigterm(tmp_path):
    parent, pf = _start_parent(tmp_path)
    log = tmp_path / "f.log"
    guard = None
    try:
        port, kid1 = _port_and_kid(pf)
        guard = _follow(port, log, GUARD_MAX_DISPLACED_GIB="100000", GUARD_MAX_FOOTPRINT_GIB="100000")
        _wait_for(lambda: log.exists() and f"armed on pid {kid1}" in log.read_text())
        parent.send_signal(signal.SIGUSR1)                      # the engine is replaced by a new pid
        _wait_for(lambda: _port_and_kid(pf)[1] != kid1)
        kid2 = _port_and_kid(pf)[1]
        _wait_for(lambda: f"re-armed on pid {kid2}" in log.read_text())
        assert guard.poll() is None
        guard.send_signal(signal.SIGTERM)
        assert guard.wait(timeout=10) == 0
        assert "KILLING" not in log.read_text()
    finally:
        if guard and guard.poll() is None:
            guard.kill()
        _stop_parent_and_child(parent, pf)


@darwin_only
def test_follow_real_process_kills_each_respawn_then_exits_4(tmp_path):
    parent, pf = _start_parent(tmp_path)
    log = tmp_path / "f.log"
    guard = None
    try:
        port, kid1 = _port_and_kid(pf)
        guard = _follow(port, log, "--max-kills", "2", GUARD_MAX_FOOTPRINT_GIB="0")   # any real process breaches
        assert guard.wait(timeout=30) == 4
        text = log.read_text()
        kid2 = _port_and_kid(pf)[1]
        assert f"KILLING pid {kid1}" in text and f"re-armed on pid {kid2}" in text and f"KILLING pid {kid2}" in text
        assert "KILL LOOP" in text
        assert parent.poll() is None, "the guard must only kill the engine child, never the server"
    finally:
        if guard and guard.poll() is None:
            guard.kill()
        _stop_parent_and_child(parent, pf)


# ---------------------------------------------------------------------------------------------------
# The displaced ceiling only counts while the watched pid is ACTIVE (rss >= active_rss). Displaced is
# system-wide: an idle engine must not be killed over another process's swap.
# ---------------------------------------------------------------------------------------------------
LIM_ACTIVE = mem_guard.Limits(max_displaced=24 * GIB, max_footprint=100 * GIB, breaches=2, active_rss=32 * GIB,
                               active_hold_s=0.0)
CALM = _sample(footprint=5 * GIB, resident=6 * GIB, compressor=0, swap_used=0)       # arms the swap floor at 0
IDLE_DISPLACED = _sample(footprint=20 * GIB, resident=4 * GIB, compressor=20 * GIB, swap_used=6 * GIB)
ACTIVE_DISPLACED = _sample(footprint=70 * GIB, resident=68 * GIB, compressor=20 * GIB, swap_used=6 * GIB)


def test_idle_pid_with_high_displaced_is_not_a_breach_and_says_so():
    assert mem_guard.breach_reason(IDLE_DISPLACED, LIM_ACTIVE) is None
    line = mem_guard.displaced_idle_skip(IDLE_DISPLACED, LIM_ACTIVE)
    assert line and "pid idle" in line and "not counted" in line


def test_active_pid_with_high_displaced_is_a_breach():
    assert "displaced" in mem_guard.breach_reason(ACTIVE_DISPLACED, LIM_ACTIVE)
    assert mem_guard.displaced_idle_skip(ACTIVE_DISPLACED, LIM_ACTIVE) is None


def test_footprint_breach_while_idle_still_kills():
    reason = mem_guard.breach_reason(_sample(footprint=101 * GIB, resident=4 * GIB), LIM_ACTIVE)
    assert reason and "footprint" in reason


def test_active_rss_zero_is_the_old_rule():
    lim0 = mem_guard.Limits(max_displaced=24 * GIB, max_footprint=100 * GIB, breaches=2, active_rss=0)
    assert mem_guard.breach_reason(IDLE_DISPLACED, lim0)
    assert mem_guard.displaced_idle_skip(IDLE_DISPLACED, lim0) is None
    assert mem_guard.Limits(1, 1, 1).active_rss == 0            # the default for existing callers


def test_active_rss_boundary_counts_at_exactly_the_threshold():
    s = _sample(resident=32 * GIB, compressor=25 * GIB)
    assert mem_guard.breach_reason(s, LIM_ACTIVE)


def _follow_script(samples, lim, log_every=1000):
    lines, killed, t = [], [], [0.0]
    queue = list(samples)

    def wait(sec):
        t[0] += sec
        assert t[0] < 5000, "runaway follower script: samples left in the queue after a kill"
        return not queue

    f = mem_guard.Follower(resolve=lambda: 100 if queue else None, sample=lambda pid: queue.pop(0),
                           kill=killed.append, wait=wait, log=lines.append, lim=lim, interval=5.0,
                           log_every=log_every, max_kills=3, kill_window_s=3600.0, clock=lambda: t[0])
    return f, lines, killed


def test_follow_idle_pid_over_displaced_is_never_killed_and_logs_once_per_interval():
    f, lines, killed = _follow_script([CALM] + [IDLE_DISPLACED] * 6, LIM_ACTIVE, log_every=3)
    assert f.run() == 0
    assert not killed
    skips = [x for x in lines if "pid idle" in x]
    assert len(skips) == 2 and not any("BREACH" in x or "KILLING" in x for x in lines)   # samples 3 and 6 only (sample 0 is the calm arm reading)


def test_follow_idle_sample_resets_the_streak():
    # one active breach, then idle (resets), then one active breach: never 2 in a row -> no kill
    f, lines, killed = _follow_script([CALM, ACTIVE_DISPLACED, IDLE_DISPLACED, ACTIVE_DISPLACED], LIM_ACTIVE)
    assert f.run() == 0
    assert not killed


def test_follow_active_pid_over_displaced_is_killed_as_before():
    f, lines, killed = _follow_script([CALM] + [ACTIVE_DISPLACED] * 2, LIM_ACTIVE)
    f.run()
    assert killed == [100] and any("KILLING pid 100: displaced" in x for x in lines)


def test_follow_idle_footprint_breach_still_kills():
    bad = _sample(footprint=101 * GIB, resident=6 * GIB)
    f, lines, killed = _follow_script([bad] * 2, LIM_ACTIVE)
    f.run()
    assert killed == [100]


def test_guard_active_rss_env_is_validated_and_logged_at_arm_time(tmp_path):
    victim = subprocess.Popen(["sleep", "5"])
    try:
        bad = subprocess.run([sys.executable, str(GUARD), "--pid", str(victim.pid)], capture_output=True, text=True,
                             timeout=60, env={**os.environ, "GUARD_ACTIVE_RSS_GIB": "-1"})
        assert bad.returncode != 0 and "GUARD_ACTIVE_RSS_GIB" in bad.stderr
        log = tmp_path / "g.log"
        p = subprocess.Popen([sys.executable, str(GUARD), "--pid", str(victim.pid), "--log", str(log)],
                             env={**os.environ, "GUARD_ACTIVE_RSS_GIB": "32", "GUARD_INTERVAL_S": "0.1"})
        time.sleep(1.5)
        p.terminate()
        p.wait(timeout=10)
        assert "rss >= 32 GiB" in log.read_text() and "active" in log.read_text()
    finally:
        victim.kill()


# ---------------------------------------------------------------------------------------------------
# Activity = the pid's CPU time growing (RSS lingers after a generation); displaced = compressor + swap
# beyond the floor (swap used at arm time, lowered whenever swap use falls below it). An idle process with a large lingering RSS
# and swap that was already used before the guard armed must not be killed.
# ---------------------------------------------------------------------------------------------------
LIM_CPU = mem_guard.Limits(max_displaced=24 * GIB, max_footprint=100 * GIB, breaches=2,
                           active_cpu_ms=250, active_hold_s=30.0)


def _cs(cpu_ms, **kw):
    """A sample at cumulative CPU `cpu_ms`; a 40 GiB lingering RSS unless overridden (the stale signal)."""
    base = dict(footprint=50 * GIB, resident=40 * GIB, compressor=0, swap_used=0)
    base.update(kw)
    return _sample(cpu_ns=int(cpu_ms * 1_000_000), **base)


def test_default_limits_do_not_gate_and_env_defaults_are_off(tmp_path):
    lim = mem_guard.Limits(1, 1, 1)
    assert not lim.gated and lim.active_cpu_ms == 0 and lim.active_hold_s == 30.0
    assert mem_guard.Limits(1, 1, 1, active_cpu_ms=1).gated and mem_guard.Limits(1, 1, 1, active_rss=1).gated


def test_idle_cpu_with_high_displaced_is_not_counted_even_at_a_large_rss():
    # rss 40 (>= 32) but CPU flat; compressor 12 + swap 14 with the swap NEW since arm.
    hi = lambda ms: _cs(ms, compressor=12 * GIB, swap_used=14 * GIB)
    f, lines, killed = _follow_script([_cs(1000)] + [hi(1000)] * 5, LIM_CPU, log_every=1)
    assert f.run() == 0
    assert not killed and not any("BREACH" in x or "KILLING" in x for x in lines)
    assert any("pid idle" in x and "not counted" in x for x in lines)


def test_active_cpu_with_new_swap_is_a_breach_and_kills():
    hi = lambda ms: _cs(ms, compressor=12 * GIB, swap_used=14 * GIB)
    f, lines, killed = _follow_script([_cs(0), hi(1000), hi(2000)], LIM_CPU)
    assert f.run() == 0
    assert killed == [100]
    assert any("KILLING pid 100: displaced" in x and "new swap 14.0" in x for x in lines)


def test_stale_swap_at_arm_with_compressor_below_ceiling_is_no_breach():
    stale = lambda ms: _cs(ms, compressor=12 * GIB, swap_used=14 * GIB)
    assert stale(0).displaced >= 24 * GIB                      # the OLD formula would have counted this
    f, lines, killed = _follow_script([stale(0), stale(1000), stale(2000), stale(3000)], LIM_CPU, log_every=1)
    assert f.run() == 0
    assert not killed and not any("BREACH" in x for x in lines)
    assert any("swap floor 14.0" in x for x in lines)           # logged at arm time


def test_swap_floor_lowers_when_swap_drops_so_later_swapping_counts():
    lines = []
    tr = mem_guard.Tracker(LIM_CPU, lines.append, clock=lambda: 0.0)
    assert tr.observe(1, _cs(0, swap_used=14 * GIB)).swap_floor == 14 * GIB
    assert tr.observe(1, _cs(10, swap_used=int(3 * GIB))).swap_floor == int(3 * GIB)
    assert tr.observe(1, _cs(20, swap_used=int(8 * GIB))).swap_floor == int(3 * GIB)   # growth never raises it
    assert any("swap floor 14.0" in x for x in lines) and any("lowered 14.0 -> 3.0" in x for x in lines)
    # 15 compressor + (14 - 3) new swap = 26 >= 24 now breaches; against the arm-time floor it would be 15.
    s = _cs(1000, compressor=15 * GIB, swap_used=14 * GIB)
    assert mem_guard.breach_reason(s, LIM_CPU, active=True, swap_floor=int(3 * GIB))
    assert mem_guard.breach_reason(s, LIM_CPU, active=True, swap_floor=14 * GIB) is None


def test_floor_survives_a_respawn_but_cpu_history_does_not():
    tr = mem_guard.Tracker(LIM_CPU, lambda _: None, clock=lambda: 0.0)
    tr.observe(1, _cs(0, swap_used=5 * GIB))
    tr.observe(1, _cs(900, swap_used=5 * GIB))
    o = tr.observe(2, _cs(5000, swap_used=7 * GIB))            # new pid: no previous reading, so no CPU delta
    assert o.swap_floor == 5 * GIB and o.cpu_delta_ms == 0 and not o.active


def test_activity_is_sticky_for_the_hold_window():
    now = [0.0]
    tr = mem_guard.Tracker(LIM_CPU, lambda _: None, clock=lambda: now[0])
    assert not tr.observe(1, _cs(0)).active                    # first sample: no delta yet
    now[0] = 5
    assert tr.observe(1, _cs(1000)).active                     # +1000 ms >= 250
    for t_, want in ((10, True), (30, True), (35, True), (36, False)):
        now[0] = t_
        assert tr.observe(1, _cs(1000)).active is want, t_      # flat CPU: held 30 s after t=5, then idle
    now[0] = 40
    assert tr.observe(1, _cs(1100)).active is False            # +100 ms is below the threshold
    now[0] = 41
    assert tr.observe(1, _cs(1400)).active is True


def test_brief_stall_mid_generation_still_kills():
    hi = lambda ms: _cs(ms, compressor=30 * GIB)
    # active, a stalled sample (flat CPU, inside the hold), active: displaced stays counted, 2 in a row kill
    f, lines, killed = _follow_script([_cs(0), hi(1000), hi(1000)], LIM_CPU)
    f.run()
    assert killed == [100]


def test_footprint_kills_an_idle_engine_regardless_of_activity():
    big = lambda ms: _cs(ms, footprint=101 * GIB)
    f, lines, killed = _follow_script([_cs(0), big(0), big(0)], LIM_CPU)
    f.run()
    assert killed == [100]


def test_rss_knob_still_marks_active_for_back_compat():
    lim = mem_guard.Limits(24 * GIB, 100 * GIB, 2, active_rss=32 * GIB, active_cpu_ms=250)
    tr = mem_guard.Tracker(lim, lambda _: None, clock=lambda: 0.0)
    assert tr.observe(1, _cs(0, resident=40 * GIB)).active


_BUSY = "while True: pass"


@darwin_only
def test_real_busy_child_is_active_and_a_sleeping_one_is_not():
    busy = subprocess.Popen([sys.executable, "-c", _BUSY])
    idle = subprocess.Popen(["sleep", "60"])
    try:
        probe = mem_guard.Probe()
        lim = mem_guard.Limits(10**15, 10**15, 2, active_cpu_ms=100, active_hold_s=0.0)
        trackers = {p.pid: mem_guard.Tracker(lim, lambda _: None) for p in (busy, idle)}
        got = {}
        for pid, tr in trackers.items():
            tr.observe(pid, probe.sample(pid))
        time.sleep(0.6)
        for pid, tr in trackers.items():
            got[pid] = tr.observe(pid, probe.sample(pid))
        assert got[busy.pid].active and got[busy.pid].cpu_delta_ms >= 100
        assert not got[idle.pid].active and got[idle.pid].cpu_delta_ms < 100
    finally:
        busy.kill()
        idle.kill()


@darwin_only
def test_guard_process_logs_the_floor_and_cpu_gate_at_arm_time(tmp_path):
    victim = subprocess.Popen(["sleep", "5"])
    try:
        log = tmp_path / "g.log"
        p = subprocess.Popen([sys.executable, str(GUARD), "--pid", str(victim.pid), "--log", str(log)],
                             env={**os.environ, "GUARD_ACTIVE_CPU_MS": "250", "GUARD_INTERVAL_S": "0.1"})
        time.sleep(1.5)
        p.terminate()
        p.wait(timeout=10)
        text = log.read_text()
        assert "swap floor" in text and "CPU grew >= 250 ms" in text and "cpu +0ms idle" in text
        bad = subprocess.run([sys.executable, str(GUARD), "--pid", str(victim.pid)], capture_output=True, text=True,
                             timeout=60, env={**os.environ, "GUARD_ACTIVE_CPU_MS": "-5"})
        assert bad.returncode != 0 and "GUARD_ACTIVE_CPU_MS" in bad.stderr
    finally:
        victim.kill()
