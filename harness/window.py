#!/usr/bin/env python3
"""One-command driver for the prefill-span experiment and the slot save/restore check. NOT RUN on the 320B model.

    window.py --deadline HH:MM --model $MODEL_DIR/<shard 00001>.gguf --out $OUT/window \\
        --prefix-file my-prefix.txt --span-prompt-file prose-3584.txt \\
        [--engine-src $ENGINE_SRC | --completion-bin B --server-bin B] [--steps build,span,cold,restore,restore48]
        [--refuse-if-listening 9000,9001] [--refuse-if-running llama-server,other-app] [--dry-run]

Steps, in order. Each refuses to start if a configured port or process is busy, or if it cannot finish before
--deadline:
  build      in --engine-src (patches 0001 + experimental 0002 already applied by you, see docs/build.md):
             build-p2 (llama-completion, llama-tokenize) and build-server-p2 (llama-server); records every
             binary's SHA-256. Skipped automatically when both --completion-bin and --server-bin are given; without
             them it needs --engine-src, and the driver stops before starting anything if that is missing.
  span       the fixed --span-prompt-file (exactly --span-prompt-tokens tokens) at -ub 512, 28, 256, 64, 128
             (interleaved), 64 GiB expert cache, greedy -n 64; picks the span S for the cold load (pick_span).
  cold       one llama-server (64 GiB, -c 65536, -b/-ub S): anchor -> prime the prefix -> save the slot at the
             prefix boundary -> reference turn on the live slot -> stop.
  restore    restart the same server -> restore the slot -> the same turn -> exactness check -> stop.
  restore48  restart at a 48 GiB expert cache (-ub 28) -> restore -> the same turn -> exactness check -> stop.

Every engine runs through runner.py with tools/mem-guard.py attached (100 GiB footprint, 16 GiB displaced), and
its pid is in <out>/run.pid while it runs. The busy check is opt-in: by default it only refuses when --port is
already listening. List the ports and process names of anything else on your machine that must not share the
GPU with this run (another model server, an image generator) in --refuse-if-listening / --refuse-if-running.
--dry-run prints every command and starts nothing; it does not probe ports or processes.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cache_residency  # noqa: E402
import evidence  # noqa: E402
import slot_cache  # noqa: E402

SPANS = [512, 28, 256, 64, 128]          # interleaved so file-cache warmth does not favour one end
SPAN_PROMPT_TOKENS = 3584                 # lcm(28, 512): every span divides it, so the decode boundary is exact

# MEASURED_COLD_TOKS was measured (docs/results.md): a 30,361-token cold prompt at 48 GiB, -ub 28, read at 5.44 tok/s.
# LONG_CONTEXT_FACTOR is an ESTIMATE used only to schedule against the deadline: a guess that a 30k prompt reads at
# about 0.85 of the rate the span experiment measures on its 3,584-token prompt. No 3.6k-token prompt was measured.
MEASURED_COLD_TOKS = 5.44
LONG_CONTEXT_FACTOR = 0.85
CHARS_PER_TOKEN_ESTIMATE = 4.0            # only for the deadline check before the server can count the real anchor


def parse_csv(text: str, kind: type = str) -> list:
    items = [x.strip() for x in text.split(",") if x.strip()]
    try:
        return [kind(x) for x in items]
    except ValueError:
        raise SystemExit(f"expected a comma-separated list of {kind.__name__}, got {text!r}")


def common_flags(model: Path, ub: int, cache_mib: int, ctx: int) -> list[str]:
    return ["-m", str(model), "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cache_mib), "-fit", "off", "-nr",
            "-c", str(ctx), "-b", str(max(ub, 28)), "-ub", str(ub), "--no-warmup"]


def engine_env(ub: int, trace: bool = True) -> dict[str, str]:
    env = {"LLAMA_MOE_CACHE_DIRECT_IO": "1", "LLAMA_MOE_CACHE_DIRECT_IO_THREADS": "8", "LLAMA_MOE_CACHE_TIMING": "1"}
    if trace:
        env["LLAMA_MOE_CACHE_DIRECT_IO_TRACE"] = "1"
    if ub > 32:
        env["LLAMA_MOE_CACHE_MAX_BATCH"] = str(ub)    # patch 0002 only; the stock fork refuses ub > 32
    return env


def server_args(model: Path, ub: int, cache_mib: int, port: int, slot_dir: Path) -> list[str]:
    return [*common_flags(model, ub, cache_mib, 65536), "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
            "--cache-prompt", "--cache-reuse", "0", "--no-context-shift", "--cache-ram", "0",
            "--ctx-checkpoints", "32", "--checkpoint-min-step", "8192", "--jinja", "--reasoning", "off",
            "--reasoning-budget", "0", "--no-webui", "-lv", "4", "--slot-save-path", str(slot_dir) + "/"]


def span_args(model: Path, ub: int, prompt_file: Path) -> list[str]:
    # --no-display-prompt: llama-completion does not echo the prompt (the fork's common/arg.cpp:1495-1501 and
    # tools/completion/completion.cpp:513, 704 at a70ed5c5); see generated_part for what else stdout holds.
    # -n 64 is a maximum: generation can stop earlier at an end-of-generation token
    return ["--verbosity", "4", "-no-cnv", "--no-display-prompt", *common_flags(model, ub, 65536, 8192),
            "--temp", "0", "-s", "1", "-n", "64", "-f", str(prompt_file)]


# What llama-completion writes to stdout in a non-interactive run (tools/completion/completion.cpp at a70ed5c5; only
# LOG(), level NONE, goes to stdout, common/log.cpp:105-108): the prompt unless --no-display-prompt (:704-709), each
# generated token's text (:709), " [end of text]\n" when an end-of-generation token stops it (:928-929), and a final
# "\n\n" before the perf summary (:949). Everything else (perf, cache totals) goes to stderr.
END_OF_TEXT = b" [end of text]\n"
FINAL_NEWLINES = b"\n\n"


def generated_part(stdout: bytes, prompt: bytes) -> bytes:
    """The generated text of a span cell's stdout: the final "\n\n", the " [end of text]" notice if present, and an
    echoed prompt if a build printed one despite --no-display-prompt are removed; nothing else is."""
    out = stdout
    if out.endswith(FINAL_NEWLINES):
        out = out[:-len(FINAL_NEWLINES)]
    if out.endswith(END_OF_TEXT):
        out = out[:-len(END_OF_TEXT)]
    if prompt and out.startswith(prompt):
        out = out[len(prompt):]
    return out


def first_diff(a: bytes, b: bytes) -> int | None:
    """Offset of the first differing byte, None if equal; a strict prefix differs at the shorter length."""
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if i is not None:
        return i
    return None if len(a) == len(b) else min(len(a), len(b))


def pick_span(cells: list[dict]) -> dict:
    """Decision rule. Eligible: completed, guard did not kill, a recorded peak footprint <= 90 GiB, non-empty
    generated text (not just whitespace or the end-of-text notice),
    and the evidence parsed with an exact prefill boundary. S = the eligible span with the highest prompt tok/s.
    The cold load uses S only if S's prompt tok/s is at least 1.5x the -ub 28 cell's; otherwise -ub 28."""
    base = next((c for c in cells if c["ub"] == 28 and c.get("eligible")), None)
    eligible = [c for c in cells if c.get("eligible")]
    if base is None:
        return {"ub": 28, "reason": "no eligible -ub 28 baseline: fall back to the measured setting", "speedup": None}
    best = max(eligible, key=lambda c: c["prompt_tok_s"])
    speedup = best["prompt_tok_s"] / base["prompt_tok_s"]
    if best["ub"] != 28 and speedup >= 1.5:
        return {"ub": best["ub"], "reason": f"-ub {best['ub']} is {speedup:.2f}x the -ub 28 prefill", "speedup": speedup}
    return {"ub": 28, "reason": f"best span gains only {speedup:.2f}x (< 1.5x): keep -ub 28", "speedup": speedup}


def cold_minutes(n_tokens: int, prompt_tok_s: float | None) -> float:
    """Estimated minutes to prefill n_tokens cold: the span's short-prompt rate scaled by the estimated
    long-context factor; with no rate, the measured 30k rate. A scheduling estimate, not a prediction."""
    rate = (prompt_tok_s or MEASURED_COLD_TOKS / LONG_CONTEXT_FACTOR) * LONG_CONTEXT_FACTOR
    return n_tokens / rate / 60.0


def estimate_anchor_tokens(prefix_file: Path, offline_ids: Path | None) -> int:
    if offline_ids is not None and offline_ids.is_file():
        import ast
        return len(ast.literal_eval(offline_ids.read_text().strip()))
    return int(len(prefix_file.read_text(encoding="utf-8")) / CHARS_PER_TOKEN_ESTIMATE) + 16


def busy_report(lsof_out: str, ps_out: str, ports: set[int], names: set[str]) -> str:
    """What holds the configured ports / process names, from `lsof -nP -iTCP -sTCP:LISTEN` and `ps -axo pid=,comm=`."""
    held = []
    for line in lsof_out.splitlines()[1:]:
        cols = line.split()
        name = cols[8] if len(cols) > 8 else ""
        port = name.rsplit(":", 1)[-1]
        if port.isdigit() and int(port) in ports:
            held.append(f"port {port} ({cols[0]})")
    for line in ps_out.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and os.path.basename(parts[1]) in names:
            held.append(f"{os.path.basename(parts[1])} pid {parts[0]}")
    return "; ".join(held)


def compare_spans(cells: list[dict], prompt: bytes) -> None:
    """Mark each cell's continuation as byte-identical to the -ub 28 cell's, or give the first differing byte offset
    WITHIN the generated part (the echoed prompt, if any, is excluded). This is a byte comparison, not a judgement of
    coherence: a different span changes float summation order, so a difference has to be read by a person."""
    base = next((c for c in cells if c["ub"] == 28), None)
    if base is None:
        return
    b28 = generated_part((Path(base["dir"]) / "engine.stdout").read_bytes(), prompt)
    for c in cells:
        gen = generated_part((Path(c["dir"]) / "engine.stdout").read_bytes(), prompt)
        c["continuation_identical_to_ub28"] = gen == b28
        c["first_diff_byte_vs_ub28"] = first_diff(gen, b28)


class Window:
    def __init__(self, args: argparse.Namespace, deadline: datetime) -> None:
        self.a = args
        self.deadline = deadline
        self.dry = args.dry_run
        self.out: Path = args.out
        self.pid_file = self.out / "run.pid"
        self.url = f"http://127.0.0.1:{args.port}"
        self.log_path = self.out / "window-log.jsonl"
        self.state_path = self.out / "window-state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        if args.completion_bin:
            self.state["completion_bin"] = str(args.completion_bin)
        if args.server_bin:
            self.state["server_bin"] = str(args.server_bin)
        self.server: subprocess.Popen | None = None

    # --- bookkeeping -----------------------------------------------------------------------------------------
    def note(self, **kw) -> None:
        kw["t"] = datetime.now().isoformat(timespec="seconds")
        print(json.dumps(kw), flush=True)
        if not self.dry:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(kw) + "\n")

    def save_state(self) -> None:
        if not self.dry:
            self.state_path.write_text(json.dumps(self.state, indent=2) + "\n")

    def minutes_left(self) -> float:
        return (self.deadline - datetime.now()).total_seconds() / 60.0

    def need(self, minutes: float, what: str) -> None:
        if self.minutes_left() < minutes:
            raise SystemExit(f"STOP before {what}: needs {minutes:.0f} min, {self.minutes_left():.0f} left to the deadline")

    def busy(self) -> str:
        """Empty when the configured ports and process names are free; else what is holding them."""
        lsof = subprocess.run(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN"], capture_output=True, text=True).stdout
        ps = subprocess.run(["ps", "-axo", "pid=,comm="], capture_output=True, text=True).stdout
        return busy_report(lsof, ps, {self.a.port, *self.a.refuse_if_listening}, set(self.a.refuse_if_running))

    def residency(self, when: str) -> None:
        """How much of the shards the OS file cache holds: the context every speed is read in."""
        if self.dry:
            self.note(step=f"residency-{when}")
            return
        rows = [cache_residency.residency(p) for p in sorted(self.a.model.parent.glob("*.gguf"))]
        total = sum(r["bytes"] for r in rows)
        res = sum(r["resident_bytes_est"] for r in rows)
        self.note(step=f"residency-{when}", resident_fraction=round(res / total, 4) if total else None,
                  resident_gb=round(res / 1e9, 2), per_file=[round(r["resident_fraction"], 4) for r in rows])

    def preflight(self, what: str) -> None:
        held = "" if self.dry else self.busy()
        if held:
            raise SystemExit(f"DEFER {what}: busy: {held}")
        if not self.dry and self.pid_file.exists() and self.pid_file.read_text().strip():
            raise SystemExit(f"DEFER {what}: {self.pid_file} is not empty (another run of this driver?)")

    # --- engines ---------------------------------------------------------------------------------------------
    def runner_cmd(self, label: str, engine: Path | str, env: dict, args: list[str], server: bool) -> list[str]:
        cmd = [self.a.python, "-I", str(HERE / "runner.py"), "--engine", str(engine), "--out-root",
               str(self.out / "runs"), "--label", label, "--guard-footprint-gib", "100", "--guard-displaced-gib", "16",
               "--guard-interval-s", "2", "--pid-file", str(self.pid_file), "--timeout-s", "36000"]
        if server:
            cmd.append("--server")
        for k, v in env.items():
            cmd += ["--env", f"{k}={v}"]
        return cmd + ["--", *args]

    def run_cell(self, label: str, engine: str, env: dict, args: list[str]) -> Path | None:
        self.preflight(label)
        cmd = self.runner_cmd(label, engine, env, args, server=False)
        self.note(step=label, cmd=cmd)
        if self.dry:
            return None
        p = subprocess.run(cmd, capture_output=True, text=True)
        try:
            return Path(json.loads(p.stdout.strip().splitlines()[-1])["dir"])
        except (ValueError, IndexError, KeyError):
            raise SystemExit(f"{label}: runner failed: {p.stderr[-800:]}")

    def start_server(self, label: str, ub: int, cache_mib: int) -> Path | None:
        self.preflight(label)
        cmd = self.runner_cmd(label, self.state.get("server_bin", "llama-server"), engine_env(ub),
                              server_args(self.a.model, ub, cache_mib, self.a.port, self.a.slot_dir), server=True)
        self.note(step=label, cmd=cmd)
        if self.dry:
            return None
        sha = self.server_identity()          # refuses before launch if the selected binary cannot be hashed
        self.note(step=f"{label}-server-binary", server_bin=self.state["server_bin"], server_sha256=sha)
        self.a.slot_dir.mkdir(parents=True, exist_ok=True)
        runner_out = self.out / f"{label}.runner.out"
        self.server = subprocess.Popen(cmd, stdout=open(runner_out, "w"), stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if self.server.poll() is not None:
                raise SystemExit(f"{label}: server runner exited early: {runner_out.read_text()[-800:]}")
            try:
                if b"ok" in urllib.request.urlopen(self.url + "/health", timeout=2).read():
                    break
            except OSError:
                pass
            time.sleep(2)
        else:
            self.stop_server()
            raise SystemExit(f"{label}: server not healthy in 10 min")
        return max((self.out / "runs").glob(f"*-{label}"), key=lambda p: p.name)

    def server_identity(self) -> str:
        """SHA-256 of the server binary selected for this run (built here or given with --server-bin), hashed now."""
        if "server_bin" not in self.state:
            raise SystemExit("no server binary: run the build step or pass --server-bin")
        try:
            return slot_cache.binary_identity(Path(self.state["server_bin"]))
        except slot_cache.Refused as e:
            raise SystemExit(str(e))

    def stop_server(self) -> None:
        if self.server is None or self.server.poll() is not None:
            return
        self.server.send_signal(signal.SIGTERM)        # the runner stops its engine group and the guard
        try:
            self.server.wait(timeout=180)
        except subprocess.TimeoutExpired:
            self.server.kill()
            self.server.wait()
        self.note(step="server-stopped", pid_file=self.pid_file.read_text() if self.pid_file.exists() else "")

    # --- steps -----------------------------------------------------------------------------------------------
    def build(self) -> None:
        self.need(20, "build")
        src = self.a.engine_src
        if src is None:
            raise SystemExit("build: --engine-src is required (or skip the step and pass --completion-bin/--server-bin)")
        base = ["-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON", "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_SHARED_LIBS=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=ON"]
        jobs = str(self.a.build_jobs)
        cmds = [
            ["cmake", "-S", str(src), "-B", str(src / "build-p2"), *base, "-DLLAMA_BUILD_SERVER=OFF"],
            ["cmake", "--build", str(src / "build-p2"), "-j", jobs, "--target", "llama-completion", "llama-tokenize"],
            ["cmake", "-S", str(src), "-B", str(src / "build-server-p2"), *base, "-DLLAMA_BUILD_SERVER=ON",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"],
            ["cmake", "--build", str(src / "build-server-p2"), "-j", jobs, "--target", "llama-server"],
        ]
        for c in cmds:
            self.note(step="build", cmd=c)
            if not self.dry:
                with open(self.out / "build.log", "a") as f:
                    if subprocess.run(c, stdout=f, stderr=subprocess.STDOUT).returncode != 0:
                        raise SystemExit(f"build failed: {' '.join(c)} (see {self.out / 'build.log'})")
        if self.dry:
            return
        comp = src / "build-p2/bin/llama-completion"
        srv = src / "build-server-p2/bin/llama-server"
        rev = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True)
        self.state.update(completion_bin=str(comp), server_bin=str(srv),
                          completion_sha256=slot_cache.sha256_file(comp), server_sha256=slot_cache.sha256_file(srv),
                          engine_commit=rev.stdout.strip() if rev.returncode == 0 else None)
        self.save_state()
        self.note(step="build-done", **{k: self.state[k] for k in ("completion_sha256", "server_sha256", "engine_commit")})

    def span(self) -> None:
        if self.a.span_prompt_file is None:
            raise SystemExit("span: --span-prompt-file is required")
        cells = []
        for ub in SPANS:
            self.need(15, f"span -ub {ub}")
            d = self.run_cell(f"span-ub{ub}", self.state.get("completion_bin", "llama-completion"), engine_env(ub),
                              span_args(self.a.model, ub, self.a.span_prompt_file))
            if d is None:
                continue
            cells.append(self.span_cell(ub, d))
            self.note(step=f"span-ub{ub}", **{k: v for k, v in cells[-1].items() if k != "dir"})
        if self.dry:
            return
        compare_spans(cells, self.a.span_prompt_file.read_bytes())
        choice = pick_span(cells)
        self.state.update(span_cells=cells, span_choice=choice)
        self.save_state()
        self.note(step="span-choice", **choice)

    def span_cell(self, ub: int, d: Path) -> dict:
        result = json.loads((d / "result.json").read_text())
        cell = {"ub": ub, "dir": str(d), "status": result["status"],
                "peak_footprint_gib": (result.get("guard_summary") or {}).get("peak_footprint_gib"), "eligible": False}
        try:
            ev = evidence.parse((d / "engine.stderr").read_text(errors="replace"), expect_direct_io=True,
                                require_decode=True).to_dict()
        except evidence.EvidenceError as e:
            cell["evidence_refused"] = f"{type(e).__name__}: {e}"
            return cell
        prefill_bytes = None
        samples = [int(l.split("read = ")[1]) for l in (d / "engine.stderr").read_text(errors="replace").splitlines()
                   if "direct I/O trace:" in l]
        n_pref = ev["prompt_tokens"] // ub
        if len(samples) >= n_pref:
            prefill_bytes = samples[n_pref - 1]
        cell.update(prompt_tokens=ev["prompt_tokens"], prompt_tok_s=ev["perf"]["prompt_tok_s"],
                    decode_tok_s=ev["perf"]["eval_tok_s"], cache=ev["cache"],
                    bytes_per_prompt_token=prefill_bytes / ev["prompt_tokens"] if prefill_bytes else None,
                    decode_bytes_per_token=ev["decode_bytes_per_token"], itl_ms=ev["itl_ms"])
        gen = generated_part((d / "engine.stdout").read_bytes(), self.a.span_prompt_file.read_bytes())
        cell["generated_bytes"] = len(gen)
        peak = cell["peak_footprint_gib"]
        # no guard sample means no recorded peak: that is not eligible, never "0 GiB"
        cell["eligible"] = (result["status"] == "completed" and ev["prompt_tokens"] == self.a.span_prompt_tokens
                            and isinstance(peak, (int, float)) and peak <= 90 and len(gen.strip()) > 0)
        return cell

    def anchor_file(self) -> Path:
        return self.out / "private" / "anchor.json"

    def cold(self) -> None:
        choice = self.state.get("span_choice") or {"ub": 28}
        ub = choice["ub"]
        rate = next((c["prompt_tok_s"] for c in self.state.get("span_cells", []) if c["ub"] == ub and c.get("eligible")),
                    None)
        est = estimate_anchor_tokens(self.a.prefix_file, self.a.offline_anchor_ids)
        minutes = cold_minutes(est, rate) + 15
        self.need(minutes + 20, f"cold load at -ub {ub} (~{minutes:.0f} min for ~{est} tokens + restore steps)")
        cache = 65536
        srv_dir = self.start_server("cold", ub, cache)
        try:
            log = (srv_dir / "engine.stderr") if srv_dir else None
            anchor_cmd = ["anchor", "--prefix-file", str(self.a.prefix_file), "--out", str(self.anchor_file())]
            if self.a.offline_anchor_ids:
                # the server's own rendering is authoritative; the offline anchor (llama-tokenize) is a cross-check
                ok = self.slot_step("anchor", [*anchor_cmd, "--offline-ids", str(self.a.offline_anchor_ids)],
                                    allow_fail=True)
                if not ok:
                    self.note(step="anchor-offline-mismatch", action="using the server's rendering without the check")
                    self.slot_step("anchor-server-only", anchor_cmd)
            else:
                self.slot_step("anchor", anchor_cmd)
            if not self.dry:
                n = json.loads(self.anchor_file().read_text())["n_tokens"]
                self.need(cold_minutes(n, rate) + 20, f"prime of {n} anchor tokens at -ub {ub}")
            self.slot_step("prime-save", ["prime-save", "--anchor", str(self.anchor_file()),
                                          "--save-dir", str(self.a.slot_dir), "--filename", self.a.slot_name,
                                          "--server-bin", str(self.state.get("server_bin", "llama-server")),
                                          "--meta", f"model={self.a.model}", "--meta", f"ub={ub}",
                                          "--meta", f"moe_cache_mib={cache}", "--meta", "ctx=65536",
                                          "--out", str(self.out / "prime-save.json")])
            self.slot_step("turn-live", ["turn", "--prefix-file", str(self.a.prefix_file), "--anchor",
                                         str(self.anchor_file()), "--user", self.a.turn_user, "--server-log", str(log),
                                         "--out", str(self.out / "private/turn-live.json")])
        finally:
            self.stop_server()
        self.state.update(cold_ub=ub)
        self.save_state()

    def restore(self, label: str, ub: int, cache: int) -> None:
        self.need(15, label)
        srv_dir = self.start_server(label, ub, cache)
        try:
            log = (srv_dir / "engine.stderr") if srv_dir else None
            self.slot_step(f"{label}-restore", ["restore", "--save-dir", str(self.a.slot_dir), "--filename",
                                                self.a.slot_name, "--expect", f"model={self.a.model}",
                                                "--server-bin", str(self.state.get("server_bin", "llama-server")),
                                                "--out", str(self.out / f"{label}-restore.json")])
            self.slot_step(f"{label}-turn", ["turn", "--prefix-file", str(self.a.prefix_file), "--anchor",
                                             str(self.anchor_file()), "--user", self.a.turn_user,
                                             "--server-log", str(log),
                                             "--out", str(self.out / f"private/turn-{label}.json")])
        finally:
            self.stop_server()
        self.slot_step(f"{label}-check", ["check", "--reference", str(self.out / "private/turn-live.json"),
                                          "--restored", str(self.out / f"private/turn-{label}.json"),
                                          "--restore-result", str(self.out / f"{label}-restore.json"),
                                          "--out", str(self.out / f"{label}-check.json")], allow_fail=True)

    def slot_step(self, name: str, args: list[str], allow_fail: bool = False) -> bool:
        cmd = [self.a.python, "-I", str(HERE / "slot_cache.py"), "--url", self.url, *args]
        self.note(step=name, cmd=cmd)
        if self.dry:
            return True
        p = subprocess.run(cmd, capture_output=True, text=True)
        self.note(step=f"{name}-result", rc=p.returncode, stdout=p.stdout[-1500:], stderr=p.stderr[-800:])
        if p.returncode != 0 and not allow_fail:
            raise SystemExit(f"{name} failed: {p.stderr[-800:]}")
        return p.returncode == 0


def resolve_build_step(steps: list[str], args: argparse.Namespace) -> tuple[list[str], bool]:
    """With both --completion-bin and --server-bin, the build step is skipped (the prebuilt binaries are used). A
    build step without --engine-src fails here, before anything starts."""
    if "build" not in steps:
        return steps, False
    if args.completion_bin and args.server_bin:
        return [s for s in steps if s != "build"], True
    if args.engine_src is None:
        raise SystemExit("the build step needs --engine-src; to use prebuilt binaries pass both --completion-bin and "
                         "--server-bin (build is then skipped), or pass --steps without build")
    return steps, False


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deadline", required=True, help="local HH:MM today (or tomorrow if already past)")
    ap.add_argument("--model", type=Path, required=True, help="the 00001-of-00006 shard; the other five sit beside it")
    ap.add_argument("--out", type=Path, required=True, help="window-log.jsonl, window-state.json, runs/, private/")
    ap.add_argument("--prefix-file", type=Path, required=True, help="UTF-8 system prefix to load, save and restore")
    ap.add_argument("--span-prompt-file", type=Path, help="prose prompt of exactly --span-prompt-tokens tokens")
    ap.add_argument("--span-prompt-tokens", type=int, default=SPAN_PROMPT_TOKENS,
                    help="token count of the span prompt; must be divisible by every span (default 3584)")
    ap.add_argument("--offline-anchor-ids", type=Path, help="optional llama-tokenize --ids of the anchor text")
    ap.add_argument("--slot-dir", type=Path, help="the server's --slot-save-path (default <out>/slots)")
    ap.add_argument("--slot-name", default="prefix.slot", help="bare file name of the saved slot")
    ap.add_argument("--turn-user", default="Hello again. Please continue from where we left off.",
                    help="the user message of the reference and restored turns")
    ap.add_argument("--port", type=int, default=8080, help="loopback port of the research server")
    ap.add_argument("--refuse-if-listening", type=lambda s: parse_csv(s, int), default=[],
                    help="comma-separated TCP ports: defer while any of them is listening (default: none)")
    ap.add_argument("--refuse-if-running", type=parse_csv, default=[],
                    help="comma-separated process names (ps comm basename): defer while any runs (default: none)")
    ap.add_argument("--engine-src", type=Path, help="engine tree with patches 0001 + 0002 applied (build step)")
    ap.add_argument("--completion-bin", type=Path,
                    help="prebuilt patched llama-completion; with --server-bin too, the build step is skipped")
    ap.add_argument("--server-bin", type=Path,
                    help="prebuilt patched llama-server; with --completion-bin too, the build step is skipped")
    ap.add_argument("--build-jobs", type=int, default=8, help="parallel compile jobs")
    ap.add_argument("--python", default=sys.executable, help="interpreter for runner.py and slot_cache.py")
    ap.add_argument("--steps", default="build,span,cold,restore,restore48",
                    help="comma-separated subset, in order, to resume from a step")
    ap.add_argument("--dry-run", action="store_true", help="print every command; start and probe nothing")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.span_prompt_tokens <= 0 or any(args.span_prompt_tokens % ub for ub in SPANS):
        raise SystemExit(f"--span-prompt-tokens must be divisible by every span {SPANS}")
    if not 0 < args.port < 65536:
        raise SystemExit("--port out of range")
    if args.slot_dir is None:
        args.slot_dir = args.out / "slots"
    if "/" in args.slot_name or not args.slot_name:
        raise SystemExit("--slot-name must be a bare file name")
    steps = parse_csv(args.steps)
    unknown = [s for s in steps if s not in ("build", "span", "cold", "restore", "restore48")]
    if unknown:
        raise SystemExit(f"unknown step(s): {', '.join(unknown)}")
    steps, skipped_build = resolve_build_step(steps, args)
    if not args.dry_run:
        if not args.model.is_file():
            raise SystemExit(f"--model not found: {args.model}")
        if not args.prefix_file.is_file():
            raise SystemExit(f"--prefix-file not found: {args.prefix_file}")
    now = datetime.now()
    try:
        hh, mm = (int(x) for x in args.deadline.split(":"))
        deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    except ValueError:
        raise SystemExit(f"--deadline expects HH:MM, got {args.deadline!r}")
    if deadline <= now:
        deadline += timedelta(days=1)
    if not args.dry_run:
        for p in (args.out, args.out / "runs", args.out / "private"):
            p.mkdir(parents=True, exist_ok=True)
        os.chmod(args.out / "private", 0o700)
    w = Window(args, deadline)
    w.note(step="start", deadline=deadline.isoformat(timespec="minutes"), steps=steps, dry_run=args.dry_run,
           build_skipped_for_prebuilt_binaries=skipped_build)
    try:
        w.residency("start")
        for s in steps:
            if s == "build":
                w.build()
            elif s == "span":
                w.span()
            elif s == "cold":
                w.cold()
            elif s == "restore":
                w.restore("restore", w.state.get("cold_ub", 28), 65536)
            elif s == "restore48":
                w.restore("restore48", 28, 49152)
    finally:
        w.stop_server()
        if not args.dry_run and w.pid_file.exists():
            w.pid_file.write_text("")
        w.residency("end")
    w.note(step="done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
