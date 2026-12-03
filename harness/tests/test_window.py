"""window.py: the decision rule, launch flags, the opt-in busy check and the dry run (no engine is started)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import window as w  # noqa: E402

MODEL = Path("models") / "shard-00001-of-00006.gguf"     # relative and never created


def cell(ub, tok_s, eligible=True):
    return {"ub": ub, "prompt_tok_s": tok_s, "eligible": eligible}


def test_large_span_is_used_only_when_it_is_at_least_1_5x_faster():
    assert w.pick_span([cell(28, 6.0), cell(512, 30.0), cell(256, 20.0)])["ub"] == 512
    assert w.pick_span([cell(28, 6.0), cell(512, 8.0)])["ub"] == 28


def test_an_ineligible_fast_span_is_ignored_and_a_missing_baseline_falls_back():
    assert w.pick_span([cell(28, 6.0), cell(512, 60.0, eligible=False), cell(128, 7.0)])["ub"] == 28
    assert w.pick_span([cell(512, 60.0)])["ub"] == 28


def test_cold_minutes_uses_the_long_context_factor():
    # with no span rate the estimate falls back to the measured 30k rate (5.44 tok/s); the 0.85 factor is an estimate
    assert abs(w.cold_minutes(30000, None) - 30000 / w.MEASURED_COLD_TOKS / 60) < 0.5
    assert w.cold_minutes(30000, 30.0) < 25


def test_server_flags_follow_the_plan(tmp_path):
    a = w.server_args(MODEL, 512, 65536, 8080, tmp_path / "slots")
    for flag in ("--parallel", "--cache-prompt", "--no-context-shift", "--jinja", "--slot-save-path"):
        assert flag in a
    assert a[a.index("--cache-reuse") + 1] == "0" and a[a.index("--cache-ram") + 1] == "0"
    assert a[a.index("--ctx-checkpoints") + 1] == "32" and a[a.index("--checkpoint-min-step") + 1] == "8192"
    assert a[a.index("-c") + 1] == "65536" and a[a.index("-ub") + 1] == "512" and a[a.index("-b") + 1] == "512"
    assert a[a.index("--port") + 1] == "8080" and a[a.index("--host") + 1] == "127.0.0.1"
    assert a[a.index("--slot-save-path") + 1].endswith("/") and a[a.index("-m") + 1] == str(MODEL)


def test_the_cap_override_is_set_only_above_32():
    assert "LLAMA_MOE_CACHE_MAX_BATCH" not in w.engine_env(28)
    assert w.engine_env(256)["LLAMA_MOE_CACHE_MAX_BATCH"] == "256"
    assert w.engine_env(28)["LLAMA_MOE_CACHE_DIRECT_IO"] == "1"


def test_span_prompt_length_divides_every_span():
    assert all(w.SPAN_PROMPT_TOKENS % ub == 0 for ub in w.SPANS)


LSOF = """COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME
someapp   101 u      5u  IPv4 0x1      0t0  TCP 127.0.0.1:9000 (LISTEN)
other     102 u      6u  IPv6 0x2      0t0  TCP *:8080 (LISTEN)
"""
PS = "  101 Some.app/Contents/MacOS/someapp\n  103 bin/imagegen\n"


def test_busy_report_only_names_what_was_configured():
    assert w.busy_report(LSOF, PS, set(), set()) == ""
    assert w.busy_report(LSOF, PS, {8080}, set()) == "port 8080 (other)"
    got = w.busy_report(LSOF, PS, {9000}, {"imagegen"})
    assert "port 9000 (someapp)" in got and "imagegen pid 103" in got


def test_refuse_lists_default_to_empty_and_parse_csv():
    args = w.build_parser().parse_args(["--deadline", "01:00", "--model", "m", "--out", "o", "--prefix-file", "p"])
    assert args.refuse_if_listening == [] and args.refuse_if_running == []
    args = w.build_parser().parse_args(["--deadline", "01:00", "--model", "m", "--out", "o", "--prefix-file", "p",
                                        "--refuse-if-listening", "9000, 9001", "--refuse-if-running", "a,b"])
    assert args.refuse_if_listening == [9000, 9001] and args.refuse_if_running == ["a", "b"]
    with pytest.raises(SystemExit):
        w.build_parser().parse_args(["--deadline", "01:00", "--model", "m", "--out", "o", "--prefix-file", "p",
                                     "--refuse-if-listening", "nine"])


def test_bad_inputs_are_refused(tmp_path):
    base = ["--model", str(MODEL), "--out", str(tmp_path / "o"), "--prefix-file", str(tmp_path / "p"),
            "--engine-src", str(tmp_path), "--dry-run"]
    with pytest.raises(SystemExit, match="HH:MM"):
        w.main(["--deadline", "soon", *base])
    with pytest.raises(SystemExit, match="unknown step"):
        w.main(["--deadline", "01:00", "--steps", "span,warp", *base])
    with pytest.raises(SystemExit, match="divisible"):
        w.main(["--deadline", "01:00", "--span-prompt-tokens", "1000", *base])
    with pytest.raises(SystemExit, match="bare file name"):
        w.main(["--deadline", "01:00", "--slot-name", "a/b", *base])
    with pytest.raises(SystemExit, match="--model not found"):
        w.main(["--deadline", "01:00", *base[:-1]])


def test_dry_run_prints_the_plan_and_starts_nothing(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(w.Window, "busy", lambda self: (_ for _ in ()).throw(AssertionError("probed in a dry run")))
    prefix = Path(__file__).resolve().parents[1] / "samples" / "sample-prefix.txt"
    deadline = (datetime.now() - timedelta(minutes=1)).strftime("%H:%M")       # rolls over: about 24 h left
    rc = w.main(["--deadline", deadline, "--dry-run", "--model", str(MODEL), "--out", str(tmp_path / "out"),
                 "--prefix-file", str(prefix), "--span-prompt-file", str(tmp_path / "span.txt"),
                 "--engine-src", str(tmp_path / "engine")])
    assert rc == 0
    out = capsys.readouterr().out
    for step in ('"step": "build"', '"step": "span-ub512"', '"step": "prime-save"', '"step": "restore48-check"'):
        assert step in out
    assert out.count('"--server-bin"') == 3            # prime-save, restore, restore48-restore hash it at use
    assert not (tmp_path / "out").exists()


def test_span_cells_disable_the_prompt_echo():
    assert "--no-display-prompt" in w.span_args(MODEL, 28, Path("p.txt"))


def test_generated_part_strips_an_echoed_prompt_only():
    assert w.generated_part(b"PROMPT continued", b"PROMPT") == b" continued"
    assert w.generated_part(b"continued", b"PROMPT") == b"continued"
    assert w.first_diff(b"abcd", b"abXd") == 2 and w.first_diff(b"ab", b"abc") == 2 and w.first_diff(b"a", b"a") is None


def _cell_dir(tmp_path, name, stdout: bytes, guard_summary='{"samples": 9, "peak_footprint_gib": 60.0}'):
    d = tmp_path / name
    d.mkdir()
    (d / "engine.stdout").write_bytes(stdout)
    (d / "engine.stderr").write_text("x\n")
    (d / "result.json").write_text('{"status": "completed", "guard_summary": ' + guard_summary + '}')
    return d


def _window(tmp_path, prompt: bytes, *extra):
    pf = tmp_path / "span.txt"
    pf.write_bytes(prompt)
    args = w.build_parser().parse_args(["--deadline", "01:00", "--model", str(MODEL), "--out", str(tmp_path / "o"),
                                        "--prefix-file", str(pf), "--span-prompt-file", str(pf), "--dry-run", *extra])
    if args.slot_dir is None:
        args.slot_dir = args.out / "slots"
    return w.Window(args, datetime.now() + timedelta(hours=1))


def test_a_cell_whose_stdout_is_only_the_echoed_prompt_is_not_eligible(tmp_path, monkeypatch):
    ev = {"prompt_tokens": w.SPAN_PROMPT_TOKENS, "perf": {"prompt_tok_s": 9.0, "eval_tok_s": 5.0}, "cache": {},
          "decode_bytes_per_token": 1.0, "itl_ms": None}
    monkeypatch.setattr(w.evidence, "parse", lambda *a, **k: type("E", (), {"to_dict": lambda self: ev})())
    win = _window(tmp_path, b"The prompt text.")
    echo_only = win.span_cell(28, _cell_dir(tmp_path, "a", b"The prompt text.\n\n"))
    assert echo_only["eligible"] is False and echo_only["generated_bytes"] == 0
    notice_only = win.span_cell(28, _cell_dir(tmp_path, "b", b" [end of text]\n\n\n"))
    assert notice_only["eligible"] is False and notice_only["generated_bytes"] == 0
    blank = win.span_cell(28, _cell_dir(tmp_path, "c", b"  \n \n\n"))
    assert blank["eligible"] is False
    real = win.span_cell(28, _cell_dir(tmp_path, "d", b" And then it went on. [end of text]\n\n\n"))
    assert real["eligible"] is True and real["generated_bytes"] == len(b" And then it went on.")
    capped = win.span_cell(28, _cell_dir(tmp_path, "e", b" It stopped at the token limit\n\n"))
    assert capped["eligible"] is True and capped["generated_bytes"] == len(b" It stopped at the token limit")


def test_generated_part_removes_exactly_the_stdout_extras():
    assert w.generated_part(b"text [end of text]\n\n\n", b"") == b"text"
    assert w.generated_part(b"text\n\n", b"") == b"text"
    assert w.generated_part(b"text\n\n\n\n", b"") == b"text\n\n"       # generated newlines are kept
    assert w.generated_part(b"P text [end of text]\n\n\n", b"P") == b" text"


def test_a_cell_without_a_recorded_peak_is_not_eligible(tmp_path, monkeypatch):
    ev = {"prompt_tokens": w.SPAN_PROMPT_TOKENS, "perf": {"prompt_tok_s": 9.0, "eval_tok_s": 5.0}, "cache": {},
          "decode_bytes_per_token": 1.0, "itl_ms": None}
    monkeypatch.setattr(w.evidence, "parse", lambda *a, **k: type("E", (), {"to_dict": lambda self: ev})())
    win = _window(tmp_path, b"P")
    no_samples = win.span_cell(28, _cell_dir(tmp_path, "a", b" text\n\n", guard_summary='{"samples": 0}'))
    assert no_samples["peak_footprint_gib"] is None and no_samples["eligible"] is False
    over = win.span_cell(28, _cell_dir(tmp_path, "b", b" text\n\n", guard_summary='{"samples": 3, "peak_footprint_gib": 91.0}'))
    assert over["eligible"] is False


def test_both_prebuilt_binaries_skip_the_build_step(tmp_path, capsys):
    prefix = Path(__file__).resolve().parents[1] / "samples" / "sample-prefix.txt"
    deadline = (datetime.now() - timedelta(minutes=1)).strftime("%H:%M")
    base = ["--deadline", deadline, "--dry-run", "--model", str(MODEL), "--out", str(tmp_path / "o"),
            "--prefix-file", str(prefix), "--span-prompt-file", str(prefix)]
    assert w.main([*base, "--completion-bin", "c", "--server-bin", "s"]) == 0
    out = capsys.readouterr().out
    assert '"build_skipped_for_prebuilt_binaries": true' in out and '"step": "build"' not in out
    with pytest.raises(SystemExit, match="needs --engine-src"):
        w.main([*base, "--completion-bin", "c"])                          # one binary: build still needed
    with pytest.raises(SystemExit, match="needs --engine-src"):
        w.main(base)
    assert w.main([*base, "--steps", "span,cold"]) == 0                    # no build step: nothing to build


def test_span_comparison_reports_offsets_inside_the_generated_part(tmp_path):
    prompt = b"The prompt text."
    cells = [{"ub": 28, "dir": str(_cell_dir(tmp_path, "a", prompt + b" same start, then A"))},
             {"ub": 512, "dir": str(_cell_dir(tmp_path, "b", b" same start, then B"))},
             {"ub": 256, "dir": str(_cell_dir(tmp_path, "c", b" same start, then A"))}]
    w.compare_spans(cells, prompt)
    assert cells[0]["continuation_identical_to_ub28"] and cells[0]["first_diff_byte_vs_ub28"] is None
    assert not cells[1]["continuation_identical_to_ub28"] and cells[1]["first_diff_byte_vs_ub28"] == 18
    assert cells[2]["continuation_identical_to_ub28"]


def test_a_prebuilt_server_binary_is_hashed_at_use_and_a_missing_one_refused(tmp_path):
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"prebuilt server")
    win = _window(tmp_path, b"p", "--server-bin", str(exe))
    assert win.server_identity() == w.slot_cache.sha256_file(exe)
    exe.write_bytes(b"replaced after startup")
    assert win.server_identity() == w.slot_cache.sha256_file(exe)          # hashed again, not cached
    gone = _window(tmp_path, b"p", "--server-bin", str(tmp_path / "missing"))
    with pytest.raises(SystemExit, match="not found"):
        gone.server_identity()
    none = _window(tmp_path, b"p")
    with pytest.raises(SystemExit, match="no server binary"):
        none.server_identity()
