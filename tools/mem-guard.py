#!/usr/bin/env python3
"""mem-guard: stop ONE model server process before it starves a macOS machine of free pages.

Why these two signals. On Apple Silicon a large model can make the machine unresponsive while the kernel's own
memory-pressure flag still reads "normal" and inactive + file-backed pages still look "available". Two numbers
stay honest in that situation:

  * DISPLACED = compressor bytes + the swap used BEYOND A FLOOR: memory the system has pushed out of RAM since
    the guard armed. The floor is the swap used when the guard armed, lowered whenever swap use falls below it
    (swap use on macOS rarely shrinks, so swap that was already used before the guard armed is not counted).
    Near zero beside a healthy model server; tens of GB when the machine is about to stall. With
    GUARD_ACTIVE_CPU_MS or GUARD_ACTIVE_RSS_GIB set, it counts only while the watched process is active.
  * the watched process's own phys_footprint (what Activity Monitor calls Memory; it includes the process's
    compressed pages, which RSS does not).

Either one over its ceiling for BREACHES consecutive samples => SIGTERM the pid, SIGKILL after KILL_GRACE_S.
A launch-time fit check cannot see this: the growth can happen hours into a run.

The sampling loop makes no forks and no growing allocations (sysctlbyname + proc_pid_rusage through ctypes,
buffers built once): a guard that needs fork() stalls in exactly the condition it exists for.

Usage:  mem-guard.py --pid <server pid> [--label NAME] [--log <file>]
        mem-guard.py --follow --port <port> --child-match <path substring> [--max-kills 3] [--label ..] [--log ..]
Env:    GUARD_MAX_DISPLACED_GIB (16)  GUARD_MAX_FOOTPRINT_GIB (104)  GUARD_INTERVAL_S (5)
        GUARD_ACTIVE_CPU_MS (0 = off; >0 = displaced counts only while the pid is ACTIVE: its CPU time grew by at
        least this many ms since the previous sample)  GUARD_ACTIVE_HOLD_S (30: active stays sticky this long
        after the last active sample)  GUARD_ACTIVE_RSS_GIB (0 = off; >0 = ALSO active while RSS >= this; RSS
        lingers after a generation, so prefer the CPU test)  GUARD_BREACHES (2)
        GUARD_LOG_EVERY (6 samples => one line / 30 s)  GUARD_KILL_GRACE_S (10)
        GUARD_KILL_WINDOW_S (3600, --follow: the window --max-kills counts in)
Exit:   0 the watched pid ended on its own (--follow: SIGTERM/SIGINT to the guard) · 3 the guard killed it
        · 4 --follow only: --max-kills reached inside the window (a kill loop; the guard stops thrashing)
        · 2 bad usage / unsupported OS

--follow: a server that respawns its engine child lazily (a front process on a port that starts the engine on
the next request) would run unguarded after a kill, because the single-pid mode exits with its pid. Follow mode
re-resolves the watched pid every sample: the CHILD of the process LISTENing on --port whose executable path
contains --child-match. A new pid logs `re-armed on pid N`; after a kill the guard does not exit, it waits for
the respawn. Resolution is libproc through ctypes (proc_listpids / proc_pidinfo / proc_pidfdinfo /
proc_pidpath) with buffers built once, no lsof/ps fork. Only the executable PATH is matched (the argv needs a
sysctl that allocates; the path is enough to tell the engine from its siblings).
DISPLACED is compressor + swap used beyond the floor: swap used rarely shrinks on macOS, so the guard remembers the
swap used when it armed (the floor, lowered whenever swap used drops below it) and counts only swap beyond it; an
old spike must not condemn an idle engine forever. The footprint ceiling is always on.
The defaults are a first calibration, not a measurement: every run logs the curve; tighten from it.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import os
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

GIB = 1 << 30
RUSAGE_INFO_V2 = 2
# struct rusage_info_v2: uint8 ri_uuid[16], then uint64 fields; phys_footprint is the 8th of them.
_RI_UUID_BYTES = 16
_RI_USER_TIME_IDX = 0       # ri_user_time / ri_system_time: mach absolute time units
_RI_SYSTEM_TIME_IDX = 1
_RI_RESIDENT_IDX = 6
_RI_FOOTPRINT_IDX = 7
_RI_V2_U64_FIELDS = 19

# libproc flavors used by the follow-mode resolver (sys/proc_info.h, sys/proc.h).
PROC_ALL_PIDS = 1
PROC_PPID_ONLY = 6
PROC_PIDLISTFDS = 1
PROC_PIDFDSOCKETINFO = 3
PROX_FDTYPE_SOCKET = 2
SOCKINFO_TCP = 2
TSI_S_LISTEN = 1               # TCPS_LISTEN
_PIDPATH_MAX = 4096            # PROC_PIDPATHINFO_MAXSIZE
_MAX_PIDS = 8192               # all-pids scan buffer (a Mac runs a few hundred)
_MAX_CHILDREN = 1024
_MAX_FDS = 16384               # a listener holding more fds than this is not one we will see
# socket_fdinfo = proc_fileinfo (24 bytes) + socket_info; offsets inside it (proc_info.h):
_SFI_SIZE = 1024               # >= sizeof(struct socket_fdinfo) (792) with slack
_SOCKET_INFO_OFF = 24
_SOI_KIND_OFF = _SOCKET_INFO_OFF + 232         # int soi_kind
_SOI_PROTO_OFF = _SOCKET_INFO_OFF + 240        # union soi_proto; tcp_sockinfo starts with an in_sockinfo (80 bytes)
_LPORT_OFF = _SOI_PROTO_OFF + 4                # in_sockinfo.insi_lport (network byte order in the low 16 bits)
_TCPSI_STATE_OFF = _SOI_PROTO_OFF + 80         # tcp_sockinfo.tcpsi_state


class _TimebaseInfo(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


class _XswUsage(ctypes.Structure):
    _fields_ = [("total", ctypes.c_uint64), ("avail", ctypes.c_uint64), ("used", ctypes.c_uint64),
                ("pagesize", ctypes.c_uint32), ("encrypted", ctypes.c_uint32)]


@dataclass(frozen=True)
class Limits:
    max_displaced: int   # bytes: compressor + swap used beyond the floor
    max_footprint: int   # bytes: the watched pid's phys_footprint
    breaches: int        # consecutive over-limit samples before the kill
    active_rss: int = 0  # bytes: the pid counts as active while its RSS is >= this (0 = off)
    active_cpu_ms: float = 0   # the pid counts as active when its CPU time grew by >= this many ms in one sample (0 = off)
    active_hold_s: float = 30.0   # an active sample keeps the pid "active" for this long

    @property
    def gated(self) -> bool:
        """True when the displaced ceiling only applies while the pid is active."""
        return self.active_rss > 0 or self.active_cpu_ms > 0


@dataclass(frozen=True)
class Sample:
    footprint: int
    resident: int
    compressor: int
    swap_used: int
    level: int           # kern.memorystatus_level, logged for calibration only (it can read calm under heavy pressure)
    cpu_ns: int = 0      # the pid's cumulative user + system CPU time, nanoseconds

    @property
    def displaced(self) -> int:
        """Compressor + ALL swap used. Not what the ceiling uses (see displaced_over); kept for logging/tests."""
        return self.compressor + self.swap_used

    def displaced_over(self, swap_floor: int) -> int:
        """Compressor + only the swap beyond `swap_floor`: what the displaced ceiling is compared with."""
        return self.compressor + max(0, self.swap_used - swap_floor)


def _is_active(s: Sample, lim: Limits, active: bool | None) -> bool:
    """`active` is the tracker's verdict; None (a bare caller with no history) falls back to the RSS test."""
    if active is not None:
        return active
    return lim.active_rss <= 0 or s.resident >= lim.active_rss


def displaced_idle_skip(s: Sample, lim: Limits, active: bool | None = None, swap_floor: int = 0) -> str | None:
    """A line when displaced is over its ceiling but the watched pid is IDLE, else None.

    Displaced (compressor + new swap) is system-wide: a VM boot or another app's model load fills it, and
    killing an idle server relieves nothing. Activity is the pid's CPU time growing (a generating Metal engine
    burns CPU driving the GPU; RSS lingers after it)."""
    disp = s.displaced_over(swap_floor)
    if lim.gated and disp >= lim.max_displaced and not _is_active(s, lim, active):
        return (f"displaced {disp / GIB:.1f} over ceiling but pid idle "
                f"(no CPU activity within {lim.active_hold_s:g}s) — not counted")
    return None


def breach_reason(s: Sample, lim: Limits, active: bool | None = None, swap_floor: int = 0) -> str | None:
    """Why this sample is over a ceiling, or None. Pure — the unit tests drive it directly.
    The footprint ceiling always applies; the displaced ceiling (compressor + swap beyond `swap_floor`) only
    while the pid is active, when the limits are gated at all."""
    disp = s.displaced_over(swap_floor)
    if disp >= lim.max_displaced and (not lim.gated or _is_active(s, lim, active)):
        return (f"displaced {disp / GIB:.1f} GiB >= {lim.max_displaced / GIB:.1f} GiB "
                f"(compressor {s.compressor / GIB:.1f} + new swap {max(0, s.swap_used - swap_floor) / GIB:.1f}; "
                f"swap {s.swap_used / GIB:.1f} floor {swap_floor / GIB:.1f})")
    if s.footprint >= lim.max_footprint:
        return f"footprint {s.footprint / GIB:.1f} GiB >= {lim.max_footprint / GIB:.1f} GiB"
    return None


@dataclass(frozen=True)
class Observation:
    active: bool
    swap_floor: int
    cpu_delta_ms: float


class Tracker:
    """The guard's memory between samples: the swap floor and the watched pid's CPU/activity history.

    Floor: swap used when first armed, lowered whenever swap used drops below it; it survives a respawn
    (swap is system-wide). CPU history is per pid: a new pid starts with no previous reading, so its first
    sample cannot be active by CPU. Active = CPU grew >= active_cpu_ms since the last sample, or RSS >=
    active_rss, and stays active for active_hold_s after the last such sample."""

    def __init__(self, lim: Limits, log: Callable[[str], None], clock: Callable[[], float] = time.monotonic) -> None:
        self.lim, self.log, self.clock = lim, log, clock
        self.floor: int | None = None
        self._pid: int | None = None
        self._cpu: int | None = None
        self._last_active: float | None = None

    def observe(self, pid: int, s: Sample) -> Observation:
        now = self.clock()
        if self.floor is None:
            self.floor = s.swap_used
            self.log(f"swap floor {self.floor / GIB:.1f} GiB (swap used at arm time; only swap beyond it counts)")
        elif s.swap_used < self.floor:
            self.log(f"swap floor lowered {self.floor / GIB:.1f} -> {s.swap_used / GIB:.1f} GiB (swap used dropped)")
            self.floor = s.swap_used
        if pid != self._pid:
            self._pid, self._cpu, self._last_active = pid, None, None
        delta_ms = 0.0
        if self._cpu is not None:
            delta_ms = max(0, s.cpu_ns - self._cpu) / 1e6
        self._cpu = s.cpu_ns
        hit = ((self.lim.active_cpu_ms > 0 and delta_ms >= self.lim.active_cpu_ms)
               or (self.lim.active_rss > 0 and s.resident >= self.lim.active_rss))
        if hit:
            self._last_active = now
        active = self._last_active is not None and now - self._last_active <= self.lim.active_hold_s
        return Observation(active, self.floor, delta_ms)


def _sample_line(prefix: str, s: Sample, o: Observation, lim: Limits) -> str:
    return (f"{prefix}footprint {s.footprint / GIB:.1f} rss {s.resident / GIB:.1f} "
            f"compressor {s.compressor / GIB:.1f} swap {s.swap_used / GIB:.1f} (floor {o.swap_floor / GIB:.1f}) "
            f"cpu +{o.cpu_delta_ms:.0f}ms {'active' if o.active else 'idle'} level {s.level}%")


class Probe:
    """Reads the sample with no fork. All ctypes buffers are allocated once, here."""

    def __init__(self, pid: int = 0) -> None:
        if sys.platform != "darwin":
            raise OSError("mem-guard reads Darwin sysctls + libproc; unsupported on " + sys.platform)
        self.pid = pid
        self._libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        self._libproc = ctypes.CDLL(ctypes.util.find_library("proc"), use_errno=True)
        self._ri = (ctypes.c_uint8 * (_RI_UUID_BYTES + 8 * _RI_V2_U64_FIELDS))()
        self._u64 = ctypes.c_uint64()
        self._u32 = ctypes.c_uint32()
        self._xsw = _XswUsage()
        self._size = ctypes.c_size_t()
        tb = _TimebaseInfo()                        # rusage times are mach absolute time units: convert once
        if self._libc.mach_timebase_info(ctypes.byref(tb)) != 0 or tb.denom == 0:
            raise OSError("mach_timebase_info failed")
        self._tb_numer, self._tb_denom = tb.numer, tb.denom

    def _sysctl(self, name: bytes, buf) -> None:
        self._size.value = ctypes.sizeof(buf)
        if self._libc.sysctlbyname(name, ctypes.byref(buf), ctypes.byref(self._size), None, 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"sysctlbyname({name.decode()}): {os.strerror(err)}")

    def sample(self, pid: int | None = None) -> Sample:
        """One reading. `pid` overrides the constructor's (follow mode re-targets every sample)."""
        pid = self.pid if pid is None else pid
        if self._libproc.proc_pid_rusage(pid, RUSAGE_INFO_V2, ctypes.byref(self._ri)) != 0:
            err = ctypes.get_errno()
            raise ProcessLookupError(err, f"proc_pid_rusage({pid}): {os.strerror(err)}")
        fields = (ctypes.c_uint64 * _RI_V2_U64_FIELDS).from_buffer(self._ri, _RI_UUID_BYTES)
        self._sysctl(b"vm.compressor_bytes_used", self._u64)
        compressor = self._u64.value
        self._sysctl(b"vm.swapusage", self._xsw)
        self._sysctl(b"kern.memorystatus_level", self._u32)
        ticks = fields[_RI_USER_TIME_IDX] + fields[_RI_SYSTEM_TIME_IDX]
        return Sample(footprint=fields[_RI_FOOTPRINT_IDX], resident=fields[_RI_RESIDENT_IDX],
                      compressor=compressor, swap_used=self._xsw.used, level=self._u32.value,
                      cpu_ns=ticks * self._tb_numer // self._tb_denom)


def ntohs(v: int) -> int:
    return ((v & 0xFF) << 8) | ((v >> 8) & 0xFF)


class PortChildResolver:
    """pid of the child (matching `match` in its executable path) of whatever LISTENs on TCP `port`.

    libproc through ctypes, every buffer allocated here once — the follow loop calls this each sample, in
    the condition where a fork would stall. The listener is found by a full scan (every pid's fd list,
    socket fds only) and then CACHED as (pid, fd); each later call re-validates it with one
    proc_pidfdinfo, so a steady state costs one syscall plus one child listing, and only a dead or
    replaced server pays the scan again. Returns None while there is no listener or no matching child.
    """

    def __init__(self, port: int, match: str) -> None:
        if sys.platform != "darwin":
            raise OSError("mem-guard reads libproc; unsupported on " + sys.platform)
        if not 0 < port < 65536:
            raise ValueError(f"port {port} out of range")
        if not match:
            raise ValueError("child match must be non-empty")
        self.port, self.match = port, match
        lib = ctypes.CDLL(ctypes.util.find_library("proc"), use_errno=True)
        lib.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        lib.proc_listpids.restype = ctypes.c_int
        lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        lib.proc_pidinfo.restype = ctypes.c_int
        lib.proc_pidfdinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.proc_pidfdinfo.restype = ctypes.c_int
        lib.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        lib.proc_pidpath.restype = ctypes.c_int
        self._lib = lib
        self._all = (ctypes.c_int * _MAX_PIDS)()
        self._kids = (ctypes.c_int * _MAX_CHILDREN)()
        self._fds = (ctypes.c_int32 * (2 * _MAX_FDS))()        # struct proc_fdinfo { int32 fd; uint32 type; }
        self._sfi = (ctypes.c_uint8 * _SFI_SIZE)()
        self._path = ctypes.create_string_buffer(_PIDPATH_MAX)
        self._kind = ctypes.c_int32.from_buffer(self._sfi, _SOI_KIND_OFF)
        self._lport = ctypes.c_int32.from_buffer(self._sfi, _LPORT_OFF)
        self._tstate = ctypes.c_int32.from_buffer(self._sfi, _TCPSI_STATE_OFF)
        self._cached: tuple[int, int] | None = None            # (listener pid, its listening socket fd)

    def _is_our_listener(self, pid: int, fd: int) -> bool:
        n = self._lib.proc_pidfdinfo(pid, fd, PROC_PIDFDSOCKETINFO, ctypes.byref(self._sfi), _SFI_SIZE)
        if n < _TCPSI_STATE_OFF + 4:
            return False
        if self._kind.value != SOCKINFO_TCP or self._tstate.value != TSI_S_LISTEN:
            return False
        return ntohs(self._lport.value & 0xFFFF) == self.port

    def _scan_pid(self, pid: int) -> int | None:
        nbytes = self._lib.proc_pidinfo(pid, PROC_PIDLISTFDS, 0, ctypes.byref(self._fds), ctypes.sizeof(self._fds))
        for i in range(max(nbytes, 0) // 8):
            if self._fds[2 * i + 1] == PROX_FDTYPE_SOCKET and self._is_our_listener(pid, self._fds[2 * i]):
                return self._fds[2 * i]
        return None

    def listener_pid(self) -> int | None:
        if self._cached is not None:
            pid, fd = self._cached
            if self._is_our_listener(pid, fd):
                return pid
            self._cached = None
        nbytes = self._lib.proc_listpids(PROC_ALL_PIDS, 0, ctypes.byref(self._all), ctypes.sizeof(self._all))
        me = os.getpid()
        for i in range(max(nbytes, 0) // 4):
            pid = self._all[i]
            if pid <= 0 or pid == me:
                continue
            fd = self._scan_pid(pid)
            if fd is not None:
                self._cached = (pid, fd)
                return pid
        return None

    def _path_of(self, pid: int) -> str:
        n = self._lib.proc_pidpath(pid, ctypes.byref(self._path), _PIDPATH_MAX)
        return self._path.raw[:n].decode("utf-8", "replace") if n > 0 else ""

    def resolve(self) -> int | None:
        parent = self.listener_pid()
        if parent is None:
            return None
        nbytes = self._lib.proc_listpids(PROC_PPID_ONLY, parent, ctypes.byref(self._kids), ctypes.sizeof(self._kids))
        found = None
        for i in range(max(nbytes, 0) // 4):
            kid = self._kids[i]
            if kid > 0 and self.match in self._path_of(kid):
                found = kid if found is None else max(found, kid)   # newest pid wins if two overlap (a respawn mid-exit)
        return found


class Follower:
    """The --follow loop with every outside effect injected, so respawn / kill / kill-loop are unit-tested
    without a machine under pressure. `resolve()` -> the pid to guard or None; `sample(pid)` raises
    ProcessLookupError when the pid is gone; `kill(pid)` ends it; `wait(seconds)` sleeps and returns True
    when the guard was told to stop. `run()` returns the process exit code."""

    def __init__(self, *, resolve: Callable[[], int | None], sample: Callable[[int], Sample],
                 kill: Callable[[int], None], wait: Callable[[float], bool], log: Callable[[str], None],
                 lim: Limits, interval: float, log_every: int, max_kills: int, kill_window_s: float,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.resolve, self.sample, self.kill, self.wait, self.log = resolve, sample, kill, wait, log
        self.lim, self.interval, self.log_every = lim, interval, log_every
        self.max_kills, self.kill_window_s, self.clock = max_kills, kill_window_s, clock
        self.kills: deque[float] = deque()
        self.tracker = Tracker(lim, log, clock)

    def run(self) -> int:
        pid: int | None = None
        last_killed: int | None = None       # a pid that survived SIGKILL must not be "re-armed" onto
        armed_once = False
        streak = n = 0
        while True:
            try:
                cand = self.resolve()
            except OSError as e:
                self.log(f"resolve failed: {e}")
                cand = pid
            if cand is not None and cand == last_killed:
                cand = None
            if cand != pid:
                if cand is None:
                    self.log(f"watched pid {pid} gone; waiting for a respawn")
                else:
                    self.log(f"{'re-armed' if armed_once else 'armed'} on pid {cand}")
                    armed_once = True
                pid, streak = cand, 0
            if pid is not None:
                try:
                    s = self.sample(pid)
                except ProcessLookupError:
                    self.log(f"pid {pid} ended; waiting for a respawn")
                    pid, streak = None, 0
                except OSError as e:
                    self.log(f"sample failed: {e}")
                else:
                    o = self.tracker.observe(pid, s)
                    reason = breach_reason(s, self.lim, o.active, o.swap_floor)
                    streak = streak + 1 if reason else 0
                    idle = None if reason else displaced_idle_skip(s, self.lim, o.active, o.swap_floor)
                    if idle and n % self.log_every == 0:
                        self.log(f"pid {pid} {idle}")
                    if reason or n % self.log_every == 0:
                        self.log(_sample_line(f"pid {pid} ", s, o, self.lim)
                                 + (f"  BREACH {streak}/{self.lim.breaches}: {reason}" if reason else ""))
                    n += 1
                    if streak >= self.lim.breaches:
                        self.log(f"KILLING pid {pid}: {reason}")
                        self.kill(pid)
                        last_killed, pid, streak = pid, None, 0
                        now = self.clock()
                        self.kills.append(now)
                        while self.kills and now - self.kills[0] > self.kill_window_s:
                            self.kills.popleft()
                        if len(self.kills) >= self.max_kills:
                            self.log(f"KILL LOOP: {len(self.kills)} kills within {self.kill_window_s:g}s "
                                     f"(--max-kills {self.max_kills}); guard exits so it stops thrashing the machine")
                            return 4
                        self.log(f"kill {len(self.kills)}/{self.max_kills}; waiting for a respawn")
            if self.wait(self.interval):
                self.log("stop requested; guard exits")
                return 0


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill(pid: int, grace_s: float, log) -> None:
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 5.0)):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return
        log(f"sent {sig.name} to {pid}")
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if not _alive(pid):
                return
            time.sleep(0.2)
    log(f"pid {pid} survived SIGKILL — kill it BY PORT by hand")


def _env_float(name: str, default: float, minimum: float) -> float:
    raw = os.environ.get(name, "")
    try:
        val = float(raw) if raw else default
    except ValueError:
        raise SystemExit(f"mem-guard: {name} must be a number, got {raw!r}")
    if val < minimum:
        raise SystemExit(f"mem-guard: {name} must be >= {minimum}, got {val}")
    return val


def _active_note(lim: Limits) -> str:
    if not lim.gated:
        return "displaced always counts (GUARD_ACTIVE_CPU_MS=0, GUARD_ACTIVE_RSS_GIB=0)"
    how = []
    if lim.active_cpu_ms > 0:
        how.append(f"CPU grew >= {lim.active_cpu_ms:g} ms/sample")
    if lim.active_rss > 0:
        how.append(f"rss >= {lim.active_rss / GIB:g} GiB")
    return f"displaced counts only while the pid is active ({' or '.join(how)}; held {lim.active_hold_s:g}s)"


def _limits_from_env() -> Limits:
    return Limits(max_displaced=int(_env_float("GUARD_MAX_DISPLACED_GIB", 16, 0) * GIB),
                  max_footprint=int(_env_float("GUARD_MAX_FOOTPRINT_GIB", 104, 0) * GIB),
                  breaches=int(_env_float("GUARD_BREACHES", 2, 1)),
                  active_rss=int(_env_float("GUARD_ACTIVE_RSS_GIB", 0, 0) * GIB),
                  active_cpu_ms=_env_float("GUARD_ACTIVE_CPU_MS", 0, 0),
                  active_hold_s=_env_float("GUARD_ACTIVE_HOLD_S", 30, 0))


def _main_follow(args) -> int:
    lim = _limits_from_env()
    interval = _env_float("GUARD_INTERVAL_S", 5, 0.05)
    log_every = int(_env_float("GUARD_LOG_EVERY", 6, 1))
    grace = _env_float("GUARD_KILL_GRACE_S", 10, 0)
    window = _env_float("GUARD_KILL_WINDOW_S", 3600, 1)
    out = open(args.log, "a", buffering=1) if args.log else sys.stderr

    def log(msg: str) -> None:
        out.write(f"{time.strftime('%m-%d %H:%M:%S')} [{args.label} follow :{args.port}] {msg}\n")

    try:
        probe = Probe()
        resolver = PortChildResolver(args.port, args.child_match)
    except (OSError, ValueError) as e:
        print(f"mem-guard: {e}", file=sys.stderr)
        return 2
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    log(f"following the child matching {args.child_match!r} of the :{args.port} listener: displaced < "
        f"{lim.max_displaced / GIB:.0f} GiB, footprint < {lim.max_footprint / GIB:.0f} GiB, {lim.breaches} consecutive "
        f"samples @ {interval:g}s, {_active_note(lim)}, exit 4 after {args.max_kills} kills in {window:g}s")
    return Follower(resolve=resolver.resolve, sample=probe.sample, kill=lambda p: _kill(p, grace, log),
                    wait=stop.wait, log=log, lim=lim, interval=interval, log_every=log_every,
                    max_kills=args.max_kills, kill_window_s=window).run()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", type=int, default=None, help="guard exactly this pid; exit when it ends or is killed")
    ap.add_argument("--follow", action="store_true",
                    help="guard the engine child of the --port listener, re-resolved every sample")
    ap.add_argument("--port", type=int, default=0, help="--follow: the TCP port whose LISTEN process is the parent")
    ap.add_argument("--child-match", default="", help="--follow: substring of the engine's executable path")
    ap.add_argument("--max-kills", type=int, default=3,
                    help="--follow: exit 4 after this many kills inside GUARD_KILL_WINDOW_S (default 3)")
    ap.add_argument("--label", default="model-server")
    ap.add_argument("--log", default="")
    args = ap.parse_args(argv)
    if args.follow:
        if args.pid is not None:
            print("mem-guard: --follow and --pid are exclusive", file=sys.stderr)
            return 2
        if not 0 < args.port < 65536 or not args.child_match or args.max_kills < 1:
            print("mem-guard: --follow needs --port 1-65535, a non-empty --child-match and --max-kills >= 1",
                  file=sys.stderr)
            return 2
        return _main_follow(args)
    if args.pid is None:
        print("mem-guard: one of --pid or --follow is required", file=sys.stderr)
        return 2
    if args.pid <= 1 or args.pid == os.getpid():
        print(f"mem-guard: refusing pid {args.pid}", file=sys.stderr)
        return 2

    lim = _limits_from_env()
    interval = _env_float("GUARD_INTERVAL_S", 5, 0.05)
    log_every = int(_env_float("GUARD_LOG_EVERY", 6, 1))
    grace = _env_float("GUARD_KILL_GRACE_S", 10, 0)

    out = open(args.log, "a", buffering=1) if args.log else sys.stderr

    def log(msg: str) -> None:
        out.write(f"{time.strftime('%m-%d %H:%M:%S')} [{args.label} pid {args.pid}] {msg}\n")

    try:
        probe = Probe(args.pid)
    except OSError as e:
        print(f"mem-guard: {e}", file=sys.stderr)
        return 2
    log(f"armed: displaced < {lim.max_displaced / GIB:.0f} GiB, footprint < {lim.max_footprint / GIB:.0f} GiB, "
        f"{lim.breaches} consecutive samples @ {interval:g}s, {_active_note(lim)}")

    tracker = Tracker(lim, log)
    streak, n = 0, 0
    while True:
        try:
            s = probe.sample()
        except ProcessLookupError:
            log("watched pid ended; guard exits")
            return 0
        except OSError as e:          # a sysctl failed: say so, keep guarding on the next tick
            log(f"sample failed: {e}")
            time.sleep(interval)
            continue
        o = tracker.observe(args.pid, s)
        reason = breach_reason(s, lim, o.active, o.swap_floor)
        streak = streak + 1 if reason else 0
        idle = None if reason else displaced_idle_skip(s, lim, o.active, o.swap_floor)
        if idle and n % log_every == 0:
            log(idle)
        if reason or n % log_every == 0:
            log(_sample_line("", s, o, lim) + (f"  BREACH {streak}/{lim.breaches}: {reason}" if reason else ""))
        if streak >= lim.breaches:
            log(f"KILLING: {reason}")
            _kill(args.pid, grace, log)
            return 3
        n += 1
        time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())
