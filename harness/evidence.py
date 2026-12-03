#!/usr/bin/env python3
"""Read a llama-completion stderr log from the MoE-streaming fork and return the evidence it supports.

    evidence.py <engine.stderr> [--no-cache] [--direct-io] [--evict-trace] [--require-decode]

Refuses (raises) instead of guessing:

* IncompleteLog: the engine did not reach normal teardown (no perf summary or no MoE cache totals), the
  log is cut mid-line, direct I/O was expected but never initialised, or the eviction trace's event lines
  do not add up to its own totals.
* PhaseAmbiguous: only when the caller asks for the decode metric (`require_decode=True`) and the
  LLAMA_MOE_CACHE_DIRECT_IO_TRACE samples cannot be split into prefill and decode exactly. Otherwise the
  decode metric is reported as unavailable, with the reason.

Phase rule. The fork logs one trace sample per ubatch that reaches the last cached layer. With -ub U and a
prompt of P tokens evaluated as a batch (P > 1), prefill is ceil(P/U) samples and decode is one sample per
`eval time ... / N runs`. The boundary is accepted only when the sample count equals ceil(P/U) + N. A
one-token prompt is folded into the eval runs by llama.cpp's perf counters, so its boundary is ambiguous.
Decode bytes/token = (cumulative read at the last sample - cumulative read at the last prefill sample) / N.

Lifetime counters (hits, misses, direct I/O reads and bytes) include prefill and are reported as lifetime.
Count-based hit rate, bytes requested by the loader, and physical device traffic are different measurements;
this parser only sees the first two.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path


class EvidenceError(Exception):
    """Base class: the log cannot support the requested evidence."""


class IncompleteLog(EvidenceError):
    pass


class PhaseAmbiguous(EvidenceError):
    pass


_NUM = r"([0-9]+(?:\.[0-9]+)?)"
RE_PROMPT = re.compile(rf"common_perf_print: prompt eval time = +{_NUM} ms / +(\d+) tokens")
RE_EVAL = re.compile(rf"common_perf_print: +eval time = +{_NUM} ms / +(\d+) runs")
RE_CACHE_STATS = re.compile(
    rf"llama_moe_cache: ubatch <= 8: hits = (\d+), misses = (\d+), hit rate = {_NUM}%, uploaded = {_NUM} MiB")
RE_CACHE_STATS_LARGE = re.compile(
    rf"llama_moe_cache: ubatch  > 8: hits = (\d+), misses = (\d+), hit rate = {_NUM}%, uploaded = {_NUM} MiB")
RE_RUN_START = re.compile(r"llama_model_loader: loaded meta data with")
RE_N_BATCH = re.compile(r"llama_context: n_batch += (\d+)")
RE_DIO_INIT = re.compile(r"MoE cache direct I/O: the missing experts of (\d+) tensors are read from the model files")
RE_DIO_TOTAL = re.compile(r"llama_moe_cache: direct I/O: reads = (\d+), read = [0-9.]+ MiB \((\d+) bytes\)")
RE_DIO_TRACE = re.compile(r"llama_moe_cache: direct I/O trace: t_us = (-?\d+), read = (\d+)")
RE_EV_GROUP = re.compile(r"llama_moe_cache: evict trace: group (\d+) types=(\S+) layers=(\S+) slots=(\d+) experts=(\d+)")
RE_EV_EVICT = re.compile(r"llama_moe_cache: evict trace: evict group=(\d+) il=(\d+) expert=(\d+) slot=(\d+)")
RE_EV_FILL = re.compile(r"llama_moe_cache: evict trace: fill group=(\d+) il=(\d+) expert=(\d+) slot=(\d+) reload=([01])")
RE_EV_TOTAL = re.compile(
    r"llama_moe_cache: evict trace: total: fills = (\d+), evictions = (\d+), reloads = (\d+), "
    r"distinct experts evicted = (\d+), distinct experts reloaded = (\d+)")
RE_CACHE_SIZE = re.compile(rf"MoE cache size = +{_NUM} MiB for +{_NUM} MiB of host experts")
RE_N_UBATCH = re.compile(r"llama_context: n_ubatch += (\d+)")
RE_LOAD = re.compile(rf"common_perf_print: +load time = +{_NUM} ms")
RE_TOTAL = re.compile(rf"common_perf_print: +total time = +{_NUM} ms / +(\d+) tokens")
# the log prefix is the time since the process started: minutes.seconds.milliseconds.microseconds
RE_STAMP = re.compile(r"^(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) ")
RE_GENERATE = re.compile(r" generate: n_ctx = ")


def _stamp_s(line: str) -> float | None:
    m = RE_STAMP.match(line)
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1e3 + int(m.group(4)) / 1e6


def _percentile(xs: list[float], q: float) -> float:
    ys = sorted(xs)
    k = (len(ys) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ys[lo] + (ys[hi] - ys[lo]) * (k - lo)


@dataclass
class EvictTrace:
    groups: list[dict] = field(default_factory=list)
    fills: int = 0
    evictions: int = 0
    reloads: int = 0
    distinct_evicted: int = 0
    distinct_reloaded: int = 0
    # independently replayed from the event lines: a fill marked reload=1 must follow an eviction of the same
    # (layer, expert); one marked reload=0 must not
    verified_reloads_after_eviction: int = 0
    per_group: dict = field(default_factory=dict)


@dataclass
class Evidence:
    prompt_tokens: int
    eval_runs: int
    n_ubatch: int | None
    cache: dict | None
    direct_io: dict | None
    evict_trace: EvictTrace | None
    trace_samples: int
    decode_bytes_per_token: float | None
    decode_metric_note: str
    perf: dict = field(default_factory=dict)
    # decode inter-token latency from the per-ubatch trace timestamps (one decode token per ubatch), ms
    itl_ms: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _last(regex: re.Pattern, lines: list[str]):
    m = None
    for line in lines:
        mm = regex.search(line)
        if mm:
            m = mm
    return m


def parse(text: str, *, expect_cache: bool = True, expect_direct_io: bool = False,
          expect_evict_trace: bool = False, require_decode: bool = False) -> Evidence:
    if not text:
        raise IncompleteLog("empty log")
    if not text.endswith("\n"):
        raise IncompleteLog("log does not end with a newline (cut mid-line)")
    lines = text.splitlines()
    _require_one_run(lines)

    prompt = _last(RE_PROMPT, lines)
    evalm = _last(RE_EVAL, lines)
    if prompt is None or evalm is None:
        raise IncompleteLog("no common_perf_print prompt/eval summary: the run did not finish generation")
    prompt_tokens = int(prompt.group(2))
    eval_runs = int(evalm.group(2))

    ub = _last(RE_N_UBATCH, lines)
    n_ubatch = int(ub.group(1)) if ub else None
    nb = _last(RE_N_BATCH, lines)
    n_batch = int(nb.group(1)) if nb else None

    cache = None
    stats = _last(RE_CACHE_STATS, lines)
    if expect_cache:
        if _last(RE_CACHE_SIZE, lines) is None:
            raise IncompleteLog("MoE cache expected but never sized at init")
        if stats is None:
            raise IncompleteLog("no MoE cache totals: the engine did not reach normal teardown")
    if stats is not None:
        large = _last(RE_CACHE_STATS_LARGE, lines)
        # two separate buckets: the engine counts ubatches of <= 8 tokens and larger ones apart; never merge them
        # into one hit rate
        cache = {"small_batch_hits": int(stats.group(1)), "small_batch_misses": int(stats.group(2)),
                 "small_batch_hit_rate_pct": float(stats.group(3)), "small_batch_uploaded_mib": float(stats.group(4)),
                 "large_batch_hits": int(large.group(1)) if large else 0,
                 "large_batch_misses": int(large.group(2)) if large else 0,
                 "large_batch_hit_rate_pct": float(large.group(3)) if large else None,
                 "large_batch_uploaded_mib": float(large.group(4)) if large else 0.0}

    direct_io = None
    dio_init = _last(RE_DIO_INIT, lines)
    dio_total = _last(RE_DIO_TOTAL, lines)
    if expect_direct_io:
        if dio_init is None:
            raise IncompleteLog("direct I/O expected but not initialised")
        if dio_total is None:
            raise IncompleteLog("direct I/O totals missing: the engine did not reach normal teardown")
    if dio_init is not None and dio_total is not None:
        direct_io = {"tensors": int(dio_init.group(1)), "lifetime_reads": int(dio_total.group(1)),
                     "lifetime_bytes": int(dio_total.group(2))}
    elif dio_init is not None or dio_total is not None:
        raise IncompleteLog("direct I/O init and totals do not both appear")

    evict = _parse_evict(lines, expect_evict_trace)
    if evict is not None and cache is not None and evict.fills != cache["small_batch_misses"] + cache["large_batch_misses"]:
        raise IncompleteLog(f"evict trace fills ({evict.fills}) differ from the cache's misses "
                            f"({cache['small_batch_misses']} + {cache['large_batch_misses']})")

    trace_ts = [int(m.group(1)) for m in (RE_DIO_TRACE.search(l) for l in lines) if m]
    samples = [int(m.group(2)) for m in (RE_DIO_TRACE.search(l) for l in lines) if m]
    if any(b < a for a, b in zip(samples, samples[1:])):
        raise IncompleteLog("direct I/O trace is not cumulative (samples decrease)")
    if samples and direct_io is not None and samples[-1] > direct_io["lifetime_bytes"]:
        raise IncompleteLog("direct I/O trace exceeds the lifetime total")

    decode, note, itl = None, "", None
    if not samples:
        note = "unavailable: no LLAMA_MOE_CACHE_DIRECT_IO_TRACE samples"
    elif n_ubatch is None:
        note = "unavailable: n_ubatch not in the log"
    elif prompt_tokens <= 1:
        note = "unavailable: a one-token prompt is counted in the eval runs, the prefill boundary is ambiguous"
    elif n_batch is None or n_batch % n_ubatch != 0 or prompt_tokens % n_ubatch != 0:
        # a short final prompt ubatch can be synchronised on its own and counted as an eval run, so the sample
        # count can reconcile with the boundary in the wrong place; only full prompt ubatches fix the boundary
        note = (f"unavailable: prompt {prompt_tokens} tokens with -b {n_batch} -ub {n_ubatch} ends on a partial "
                f"ubatch, so the prefill/decode boundary cannot be placed independently")
    else:
        n_prefill = math.ceil(prompt_tokens / n_ubatch)
        if len(samples) != n_prefill + eval_runs:
            note = (f"unavailable: {len(samples)} trace samples != ceil({prompt_tokens}/{n_ubatch}) prefill + "
                    f"{eval_runs} decode")
        elif eval_runs == 0:
            note = "unavailable: no decode steps"
        else:
            decode = (samples[-1] - samples[n_prefill - 1]) / eval_runs
            note = f"decode bytes/token over {eval_runs} decode steps after {n_prefill} prefill samples"
            gaps = [(b - a) / 1e3 for a, b in zip(trace_ts[n_prefill - 1:], trace_ts[n_prefill:])]
            if gaps:
                itl = {"n": len(gaps), "median": _percentile(gaps, 0.5), "p90": _percentile(gaps, 0.9),
                       "p99": _percentile(gaps, 0.99), "max": max(gaps)}
    if require_decode and decode is None:
        raise PhaseAmbiguous(note)

    perf = {"prompt_ms": float(prompt.group(1)), "eval_ms": float(evalm.group(1))}
    perf["prompt_tok_s"] = prompt_tokens / perf["prompt_ms"] * 1e3 if perf["prompt_ms"] > 0 else None
    perf["eval_tok_s"] = eval_runs / perf["eval_ms"] * 1e3 if perf["eval_ms"] > 0 else None
    lm = _last(RE_LOAD, lines)
    perf["load_ms"] = float(lm.group(1)) if lm else None
    tm = _last(RE_TOTAL, lines)
    perf["total_ms"] = float(tm.group(1)) if tm else None
    gen = next((l for l in lines if RE_GENERATE.search(l)), None)
    perf["process_start_to_generate_s"] = _stamp_s(gen) if gen else None

    return Evidence(prompt_tokens=prompt_tokens, eval_runs=eval_runs, n_ubatch=n_ubatch, cache=cache,
                    direct_io=direct_io, evict_trace=evict, trace_samples=len(samples),
                    decode_bytes_per_token=decode, decode_metric_note=note, perf=perf, itl_ms=itl)


def _require_one_run(lines: list[str]) -> None:
    """One engine run per file, and its teardown footers in the order the engine writes them.

    A second (possibly truncated) run appended to a complete first one, or a log cut between footers, must not
    pass as one complete run."""
    def where(rx: re.Pattern) -> list[int]:
        return [i for i, l in enumerate(lines) if rx.search(l)]
    starts = where(RE_RUN_START)
    if len(starts) > 1:
        raise IncompleteLog(f"{len(starts)} engine runs in one log")
    order = [("perf eval", RE_EVAL), ("cache small-batch footer", RE_CACHE_STATS),
             ("cache large-batch footer", RE_CACHE_STATS_LARGE), ("direct I/O footer", RE_DIO_TOTAL),
             ("evict trace footer", RE_EV_TOTAL)]
    last_pos, last_name = -1, ""
    for name, rx in order:
        hits = where(rx)
        if len(hits) > 1:
            raise IncompleteLog(f"{name} appears {len(hits)} times: more than one run in the log")
        if hits:
            if hits[0] < last_pos:
                raise IncompleteLog(f"{name} comes before {last_name}: footers out of order")
            last_pos, last_name = hits[0], name
    if starts and last_pos >= 0 and starts[0] > last_pos:
        raise IncompleteLog("a run starts after the footers")


def _parse_evict(lines: list[str], expected: bool) -> EvictTrace | None:
    groups = [m for m in (RE_EV_GROUP.search(l) for l in lines) if m]
    total = _last(RE_EV_TOTAL, lines)
    if not groups and total is None:
        if expected:
            raise IncompleteLog("eviction trace expected (LLAMA_MOE_CACHE_EVICT_TRACE=1) but absent")
        return None
    if total is None:
        raise IncompleteLog("eviction trace has no totals: the engine did not reach normal teardown")
    ev = EvictTrace(groups=[{"group": int(g.group(1)), "types": g.group(2), "layers": g.group(3),
                             "slots": int(g.group(4)), "experts": int(g.group(5))} for g in groups])
    evicted: set[tuple[int, int]] = set()
    reloaded: set[tuple[int, int]] = set()
    per_group: dict[int, dict[str, int]] = {}
    for line in lines:
        m = RE_EV_EVICT.search(line)
        if m:
            g, key = int(m.group(1)), (int(m.group(2)), int(m.group(3)))
            evicted.add(key)
            ev.evictions += 1
            per_group.setdefault(g, {"fills": 0, "evictions": 0, "reloads": 0})["evictions"] += 1
            continue
        m = RE_EV_FILL.search(line)
        if m:
            g, key, flag = int(m.group(1)), (int(m.group(2)), int(m.group(3))), m.group(5) == "1"
            ev.fills += 1
            pg = per_group.setdefault(g, {"fills": 0, "evictions": 0, "reloads": 0})
            pg["fills"] += 1
            if flag != (key in evicted):
                raise IncompleteLog(f"fill of layer {key[0]} expert {key[1]} says reload={int(flag)} but the log "
                                    f"{'has no' if flag else 'has an'} earlier eviction of it")
            if flag:
                ev.reloads += 1
                ev.verified_reloads_after_eviction += 1
                pg["reloads"] += 1
                reloaded.add(key)
    ev.distinct_evicted = len(evicted)
    ev.distinct_reloaded = len(reloaded)
    ev.per_group = {str(k): v for k, v in sorted(per_group.items())}
    want = tuple(int(total.group(i)) for i in range(1, 6))
    got = (ev.fills, ev.evictions, ev.reloads, ev.distinct_evicted, ev.distinct_reloaded)
    if want != got:
        raise IncompleteLog(f"eviction trace events {got} do not add up to its totals {want}")
    return ev


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path, help="the engine's stderr, written with --verbosity 4")
    ap.add_argument("--no-cache", action="store_true", help="resident arm: no MoE cache expected")
    ap.add_argument("--direct-io", action="store_true", help="require direct I/O init and totals")
    ap.add_argument("--evict-trace", action="store_true", help="require the 0001 patch's eviction trace")
    ap.add_argument("--require-decode", action="store_true",
                    help="exit 1 unless decode bytes/token can be computed exactly")
    args = ap.parse_args(argv)
    try:
        ev = parse(args.log.read_text(errors="replace"), expect_cache=not args.no_cache,
                   expect_direct_io=args.direct_io, expect_evict_trace=args.evict_trace,
                   require_decode=args.require_decode)
    except EvidenceError as e:
        print(f"REFUSED ({type(e).__name__}): {e}", file=sys.stderr)
        return 1
    print(json.dumps(ev.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
