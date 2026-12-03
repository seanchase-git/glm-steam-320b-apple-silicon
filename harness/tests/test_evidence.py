"""The evidence parser refuses incomplete and phase-ambiguous logs and counts reloads from the events."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence  # noqa: E402
from evidence import IncompleteLog, PhaseAmbiguous, parse  # noqa: E402

INIT = [
    "0.00.010.000 I llama_model_loader: loaded meta data with 77 key-value pairs and 1412 tensors from x.gguf",
    "0.00.050.000 I llama_context: n_batch               = 2",
    "0.00.050.000 I llama_context: n_ubatch              = 2",
    "0.00.057.350 I impl:       MTL0 MoE cache size =     8.75 MiB for 31.09 MiB of host experts",
    "0.00.057.000 I init_direct_io: MoE cache direct I/O: the missing experts of 12 tensors are read from the model "
    "files without the page cache, 8 read threads",
]
GROUPS = [
    "0.00.056.874 I llama_moe_cache: evict trace: group 0 types=q4_K/q4_K/q6_K layers=1,4 slots=2 experts=4",
]


def perf(prompt_tokens: int, runs: int) -> list[str]:
    return [
        f"0.01.054.595 I common_perf_print: prompt eval time =       5.00 ms /    {prompt_tokens} tokens (x)",
        f"0.01.054.596 I common_perf_print:        eval time =     991.14 ms /   {runs} runs   (x)",
    ]


def totals(hits: int, misses: int, reads: int, nbytes: int) -> list[str]:
    return [
        f"0.01.054.699 I llama_moe_cache: ubatch <= 8: hits = {hits}, misses = {misses}, hit rate = 50.00%, "
        f"uploaded = 1.00 MiB",
        f"0.01.054.700 I llama_moe_cache: direct I/O: reads = {reads}, read = 1.00 MiB ({nbytes} bytes)",
    ]


def trace(values: list[int]) -> list[str]:
    return [f"0.00.1{i:02d}.000 I llama_moe_cache: direct I/O trace: t_us = {1000 + i}, read = {v}"
            for i, v in enumerate(values)]


def ev_total(fills, evictions, reloads, d_ev, d_rel):
    return [f"0.01.054.703 I llama_moe_cache: evict trace: total: fills = {fills}, evictions = {evictions}, "
            f"reloads = {reloads}, distinct experts evicted = {d_ev}, distinct experts reloaded = {d_rel}"]


def fill(il, e, slot, reload):
    return f"I llama_moe_cache: evict trace: fill group=0 il={il} expert={e} slot={slot} reload={reload}"


def evict(il, e, slot):
    return f"I llama_moe_cache: evict trace: evict group=0 il={il} expert={e} slot={slot}"


# expert 0 filled, evicted by 2, then filled again (a reload); 3 fills, 2 evictions in all
EVENTS = [fill(1, 0, 0, 0), fill(1, 1, 1, 0), evict(1, 0, 0), fill(1, 2, 0, 0), evict(1, 1, 1), fill(1, 0, 1, 1)]


def log(*parts: list[str]) -> str:
    return "\n".join(line for p in parts for line in p) + "\n"


def full_log(**kw) -> str:
    return log(INIT, GROUPS, kw.get("events", EVENTS), kw.get("trace", trace([10, 20, 30, 50, 80])),
               perf(kw.get("prompt", 4), kw.get("runs", 3)), totals(5, 4, 9, 100),
               kw.get("ev_total", ev_total(4, 2, 1, 2, 1)))


def test_complete_log_yields_lifetime_counters_reloads_and_decode_bytes():
    ev = parse(full_log(), expect_direct_io=True, expect_evict_trace=True, require_decode=True)
    assert ev.cache["small_batch_misses"] == 4 and ev.cache["small_batch_hits"] == 5
    assert ev.cache["large_batch_hit_rate_pct"] is None
    assert ev.direct_io == {"tensors": 12, "lifetime_reads": 9, "lifetime_bytes": 100}
    t = ev.evict_trace
    assert (t.fills, t.evictions, t.reloads, t.verified_reloads_after_eviction) == (4, 2, 1, 1)
    assert (t.distinct_evicted, t.distinct_reloaded) == (2, 1)
    assert t.per_group == {"0": {"fills": 4, "evictions": 2, "reloads": 1}}
    # prompt 4 tokens at -ub 2 = 2 prefill samples; decode = (80 - 20) / 3
    assert ev.decode_bytes_per_token == pytest.approx(20.0)


@pytest.mark.parametrize("drop, message", [
    ("common_perf_print", "perf"),
    ("ubatch <= 8", "MoE cache totals"),
    ("direct I/O: reads", "direct I/O totals"),
    ("evict trace: total", "no totals"),
    ("MoE cache size", "never sized"),
])
def test_log_without_teardown_markers_is_refused(drop, message):
    text = "".join(l + "\n" for l in full_log().splitlines() if drop not in l)
    with pytest.raises(IncompleteLog, match=message):
        parse(text, expect_direct_io=True, expect_evict_trace=True)


def test_log_cut_mid_line_is_refused():
    with pytest.raises(IncompleteLog, match="mid-line"):
        parse(full_log()[:-5], expect_direct_io=True)


def test_empty_log_is_refused():
    with pytest.raises(IncompleteLog):
        parse("")


def test_direct_io_expected_but_not_initialised_is_refused():
    text = "".join(l + "\n" for l in full_log().splitlines() if "init_direct_io" not in l)
    with pytest.raises(IncompleteLog, match="not initialised"):
        parse(text, expect_direct_io=True)


def test_eviction_events_that_do_not_add_up_to_totals_are_refused():
    with pytest.raises(IncompleteLog, match="do not add up"):
        parse(full_log(ev_total=ev_total(4, 2, 2, 2, 1)), expect_evict_trace=True)


def test_reload_flag_without_an_earlier_eviction_is_refused():
    events = [fill(1, 0, 0, 1)]
    with pytest.raises(IncompleteLog, match="no earlier eviction"):
        parse(full_log(events=events, ev_total=ev_total(1, 0, 1, 0, 1)), expect_evict_trace=True)


def test_fill_after_eviction_marked_fresh_is_refused():
    events = [fill(1, 0, 0, 0), evict(1, 0, 0), fill(1, 0, 0, 0)]
    with pytest.raises(IncompleteLog, match="has an earlier eviction"):
        parse(full_log(events=events, ev_total=ev_total(2, 1, 0, 1, 0)), expect_evict_trace=True)


def test_fills_must_match_the_cache_misses():
    events = EVENTS[:2]
    with pytest.raises(IncompleteLog, match="differ from the cache's misses"):
        parse(full_log(events=events, ev_total=ev_total(2, 0, 0, 0, 0)), expect_evict_trace=True)


def test_expected_evict_trace_absent_is_refused():
    text = "".join(l + "\n" for l in full_log().splitlines() if "evict trace" not in l)
    with pytest.raises(IncompleteLog, match="expected"):
        parse(text, expect_evict_trace=True)


def test_sample_count_that_does_not_reconcile_is_phase_ambiguous():
    text = full_log(trace=trace([10, 20, 30, 50]))      # 4 samples, 2 prefill + 3 decode expected
    ev = parse(text)
    assert ev.decode_bytes_per_token is None and "!=" in ev.decode_metric_note
    with pytest.raises(PhaseAmbiguous):
        parse(text, require_decode=True)


def test_one_token_prompt_is_phase_ambiguous():
    text = full_log(prompt=1, trace=trace([10, 20, 30]))
    with pytest.raises(PhaseAmbiguous, match="one-token prompt"):
        parse(text, require_decode=True)


def test_no_trace_reports_decode_unavailable_but_parses():
    text = "".join(l + "\n" for l in full_log().splitlines() if "direct I/O trace" not in l)
    ev = parse(text)
    assert ev.decode_bytes_per_token is None and ev.decode_metric_note.startswith("unavailable")


def test_trace_must_be_cumulative_and_within_the_lifetime_total():
    with pytest.raises(IncompleteLog, match="not cumulative"):
        parse(full_log(trace=trace([10, 20, 15, 50, 80])))
    with pytest.raises(IncompleteLog, match="exceeds"):
        parse(full_log(trace=trace([10, 20, 30, 50, 800])))


def test_resident_log_parses_without_cache():
    text = log(perf(4, 3))
    ev = parse(text, expect_cache=False)
    assert ev.cache is None and ev.direct_io is None and ev.evict_trace is None


def test_cli_exit_codes(tmp_path):
    good = tmp_path / "good.log"
    good.write_text(full_log())
    bad = tmp_path / "bad.log"
    bad.write_text(full_log()[:-5])
    assert evidence.main([str(good), "--direct-io", "--evict-trace", "--require-decode"]) == 0
    assert evidence.main([str(bad)]) == 1


def test_perf_and_inter_token_latency_from_trace_timestamps():
    ev = parse(full_log(), require_decode=True)
    assert ev.perf["prompt_tok_s"] == pytest.approx(4 / 5e-3)
    assert ev.perf["eval_tok_s"] == pytest.approx(3 / 0.99114)
    # trace t_us 1000..1004: decode gaps after the 2nd (last prefill) sample are 1 us each
    assert ev.itl_ms["n"] == 3 and ev.itl_ms["median"] == pytest.approx(0.001)


def test_prompt_ending_on_a_partial_ubatch_has_no_decode_metric():
    # 3 prompt tokens at -ub 2: the last prompt token can be counted as an eval run, so 2 + 3 samples reconcile
    # with the boundary in the wrong place; the boundary is not independent
    text = full_log(prompt=3, trace=trace([10, 20, 30, 50, 80]))
    ev = parse(text)
    assert ev.decode_bytes_per_token is None and "partial ubatch" in ev.decode_metric_note
    with pytest.raises(PhaseAmbiguous):
        parse(text, require_decode=True)


def test_two_runs_in_one_log_are_refused():
    with pytest.raises(IncompleteLog, match="engine runs|more than one run"):
        parse(full_log() + full_log())


def test_complete_run_followed_by_a_truncated_second_run_is_refused():
    second = "".join(l + "\n" for l in full_log().splitlines()[:5])
    with pytest.raises(IncompleteLog, match="engine runs"):
        parse(full_log() + second)


def test_footers_out_of_order_are_refused():
    lines = full_log().splitlines()
    i = next(i for i, l in enumerate(lines) if "ubatch <= 8" in l)
    j = next(i for i, l in enumerate(lines) if "direct I/O: reads" in l)
    lines[i], lines[j] = lines[j], lines[i]
    with pytest.raises(IncompleteLog, match="out of order"):
        parse("\n".join(lines) + "\n")


def test_large_batch_bucket_is_reported_separately():
    extra = ["0.01.054.699 I llama_moe_cache: ubatch  > 8: hits = 7, misses = 3, hit rate = 70.00%, uploaded = 2.00 MiB"]
    lines = full_log().splitlines()
    i = next(i for i, l in enumerate(lines) if "ubatch <= 8" in l)
    text = "\n".join(lines[:i + 1] + extra + lines[i + 1:]) + "\n"
    with pytest.raises(IncompleteLog, match="differ from the cache's misses"):
        parse(text, expect_evict_trace=True)       # 4 fills vs 4 + 3 misses
    ev = parse("".join(l + "\n" for l in text.splitlines() if "evict trace" not in l))
    assert ev.cache["large_batch_hits"] == 7 and ev.cache["large_batch_hit_rate_pct"] == 70.0
    assert ev.cache["small_batch_hit_rate_pct"] == 50.0
