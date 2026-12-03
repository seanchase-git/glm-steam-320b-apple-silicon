#!/usr/bin/env python3
"""Resident vs streamed (evicting) output parity on the churn fixture, every run through runner.py.

    churn_matrix.py --engine <patched llama-completion> --orig-engine <unpatched llama-completion> \\
        --orig-engine-sha256 <hash> --fixture-manifest $OUT/fixture/fixture-manifest.json --out-root $OUT/parity

Matrix: layout {single file, 6 shards with straddling expert triplets} x prompt {P1, P2} x arm
  resident      -ngl 99, experts on the GPU, no MoE cache (the reference)
  stream-9      --cpu-moe --moe-cache-mib 9,  direct I/O, eviction + direct-I/O traces (evicts on nearly every token)
  stream-16     --cpu-moe --moe-cache-mib 16, direct I/O, eviction + direct-I/O traces
  stream-9-orig the same as stream-9 on an unpatched build of the pinned fork (no eviction trace): lets the
                patched and unpatched builds' stdout and recorded counters be compared for this arm
Greedy, same seed, --ignore-eos. Every output is compared byte for byte with the resident output of the single
file for the same prompt. Any difference is reported with the first differing byte; nothing is retried.

Writes <out-root>/matrix-summary.json; exit 0 only if every run completed, every log parsed, and every output
matched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence  # noqa: E402

# generic sentences; the recorded run in docs/eviction-parity.md used different prompts (not included)
PROMPTS = {
    "P1": "Light rain is expected after noon, clearing by early evening",
    "P2": "The next train to the coast leaves at nine and stops twice",
}
COMMON = ["--verbosity", "4", "-no-cnv", "-ngl", "99", "-fit", "off", "-nr", "-c", "1024", "-b", "2", "-ub", "2",
          "--no-warmup", "--temp", "0", "-s", "1", "--ignore-eos"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def first_diff(a: bytes, b: bytes) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", type=Path, required=True, help="llama-completion built with patch 0001 (eviction trace)")
    ap.add_argument("--orig-engine", type=Path, required=True, help="llama-completion built from the unpatched fork")
    ap.add_argument("--orig-engine-sha256", required=True, help="SHA-256 the unpatched binary must have")
    ap.add_argument("--fixture-manifest", type=Path, required=True, help="written by make_churn_fixture.py")
    ap.add_argument("--out-root", type=Path, required=True, help="runs/ and matrix-summary.json go here")
    ap.add_argument("-n", type=int, default=400, help="tokens to generate per run (--ignore-eos)")
    ap.add_argument("--python", default=sys.executable, help="interpreter for runner.py")
    args = ap.parse_args(argv)

    fx = json.loads(args.fixture_manifest.read_text())
    layouts = {"single": fx["single"]["path"], "split": fx["split"]["first"]}
    arms = {
        "resident": (args.engine, "", [], {}),
        "stream-9": (args.engine, "", ["--cpu-moe", "--moe-cache-mib", "9"],
                     {"LLAMA_MOE_CACHE_DIRECT_IO": "1", "LLAMA_MOE_CACHE_EVICT_TRACE": "1",
                      "LLAMA_MOE_CACHE_DIRECT_IO_TRACE": "1"}),
        "stream-16": (args.engine, "", ["--cpu-moe", "--moe-cache-mib", "16"],
                      {"LLAMA_MOE_CACHE_DIRECT_IO": "1", "LLAMA_MOE_CACHE_EVICT_TRACE": "1",
                       "LLAMA_MOE_CACHE_DIRECT_IO_TRACE": "1"}),
        "stream-9-orig": (args.orig_engine, args.orig_engine_sha256, ["--cpu-moe", "--moe-cache-mib", "9"],
                          {"LLAMA_MOE_CACHE_DIRECT_IO": "1", "LLAMA_MOE_CACHE_DIRECT_IO_TRACE": "1"}),
    }
    runs_root = args.out_root / "runs"
    rows = []
    ok = True
    for layout, model in layouts.items():
        for pk, prompt in PROMPTS.items():
            for arm, (engine, want_sha, extra, env) in arms.items():
                label = f"{layout}-{pk}-{arm}"
                cmd = [args.python, "-I", str(HERE / "runner.py"), "--engine", str(engine), "--out-root",
                       str(runs_root), "--label", label, "--guard-footprint-gib", "8", "--guard-displaced-gib", "16",
                       "--guard-interval-s", "0.5", "--timeout-s", "600"]
                if want_sha:
                    cmd += ["--expect-engine-sha256", want_sha]
                for k, v in env.items():
                    cmd += ["--env", f"{k}={v}"]
                cmd += ["--", *COMMON, "-m", model, "-p", prompt, "-n", str(args.n), *extra]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                try:
                    run_dir = Path(json.loads(proc.stdout.strip().splitlines()[-1])["dir"])
                except (ValueError, IndexError, KeyError):
                    rows.append({"label": label, "error": f"runner rc={proc.returncode}: {proc.stderr[-500:]}"})
                    ok = False
                    continue
                result = json.loads((run_dir / "result.json").read_text())
                row = {"label": label, "layout": layout, "prompt": pk, "arm": arm, "dir": str(run_dir),
                       "status": result["status"], "engine_sha256": json.loads(
                           (run_dir / "manifest.json").read_text())["engine_sha256"]}
                out_bytes = (run_dir / "engine.stdout").read_bytes()
                row["output_sha256"] = sha256_bytes(out_bytes)
                row["output_bytes"] = len(out_bytes)
                try:
                    ev = evidence.parse((run_dir / "engine.stderr").read_text(errors="replace"),
                                        expect_cache=arm != "resident", expect_direct_io=arm != "resident",
                                        expect_evict_trace=arm in ("stream-9", "stream-16"),
                                        require_decode=False)
                    d = ev.to_dict()
                    row["evidence"] = {k: d[k] for k in ("prompt_tokens", "eval_runs", "cache", "direct_io",
                                                        "decode_bytes_per_token", "decode_metric_note")}
                    if d["evict_trace"]:
                        et = dict(d["evict_trace"])
                        row["evidence"]["evict_trace"] = et
                    if arm in ("stream-9", "stream-16") and not (d["evict_trace"] or {}).get(
                            "verified_reloads_after_eviction"):
                        row["evidence_refused"] = "no verified reload of an evicted expert: the arm proves nothing"
                        ok = False
                except evidence.EvidenceError as e:
                    row["evidence_refused"] = f"{type(e).__name__}: {e}"
                    ok = False
                if result["status"] != "completed":
                    ok = False
                rows.append(row)
                print(f"{label}: {result['status']} out={row['output_sha256'][:16]}", flush=True)

    # parity against the resident single-file output of the same prompt
    ref = {r["prompt"]: r for r in rows if r.get("layout") == "single" and r.get("arm") == "resident"}
    for r in rows:
        if "output_sha256" not in r or r["prompt"] not in ref:
            continue
        rr = ref[r["prompt"]]
        r["matches_reference"] = r["output_sha256"] == rr["output_sha256"]
        if not r["matches_reference"]:
            ok = False
            a = Path(rr["dir"], "engine.stdout").read_bytes()
            b = Path(r["dir"], "engine.stdout").read_bytes()
            r["first_diff_byte"] = first_diff(a, b)

    summary = {"fixture_manifest": str(args.fixture_manifest),
               "fixture_single_sha256": fx["single"]["sha256"],
               "fixture_split_sha256": [s["sha256"] for s in fx["split"]["shards"]],
               "straddling_layers": fx["split"]["straddling_layers"], "n_predict": args.n, "prompts": PROMPTS,
               "common_args": COMMON, "all_ok": ok, "runs": rows}
    (args.out_root / "matrix-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"all_ok": ok, "runs": len(rows)}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
