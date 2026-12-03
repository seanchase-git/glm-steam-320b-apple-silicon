#!/usr/bin/env python3
"""Multi-turn wait on one llama-server slot, with a long fixed system prefix kept in the slot between turns.

    server_turns.py --url http://127.0.0.1:8080 --prefix-file <system prefix text> --user "<msg 1>" --user "<msg 2>"
                    [--user ...] --server-log <server stderr> --guard-log <guard.log> --out <dir> [--max-tokens 300]

Turn k sends: system(prefix) + user1 + assistant1 + ... + user k (OpenAI chat, streamed, greedy, cache_prompt).
Per turn it records: time to first streamed token (content or reasoning), total wall, the server's own `timings`
(prompt_n = tokens evaluated, cache_n = tokens reused from the slot, prompt/predicted ms and tok/s), the direct-I/O
bytes read during the turn (difference of the cumulative LLAMA_MOE_CACHE_DIRECT_IO_TRACE samples in the server
log before and after), and the peak footprint the guard saw during the turn.

The server must be started with -lv 4 (or any level that prints the trace) and
LLAMA_MOE_CACHE_DIRECT_IO_TRACE=1, its stderr written to --server-log; the guard log is runner.py's guard.log.
Text (prefix, user messages, replies) goes only to <out>/private/; <out>/turns.json holds hashes, token counts and
numbers only, so it can be shared without the text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

RE_TRACE = re.compile(r"direct I/O trace: t_us = (-?\d+), read = (\d+)")
RE_GUARD = re.compile(r"^(\d\d-\d\d \d\d:\d\d:\d\d) .*footprint ([0-9.]+) rss ([0-9.]+) compressor ([0-9.]+) swap ([0-9.]+)")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def last_trace_bytes(log: Path) -> int | None:
    v = None
    with open(log, errors="replace") as f:
        for line in f:
            m = RE_TRACE.search(line)
            if m:
                v = int(m.group(2))
    return v


def guard_peak_since(log: Path, since_epoch: float) -> dict:
    stamp = time.strftime("%m-%d %H:%M:%S", time.localtime(since_epoch))
    peak = {"footprint_gib": 0.0, "compressor_gib": 0.0, "swap_gib": 0.0, "samples": 0}
    for line in log.read_text(errors="replace").splitlines():
        m = RE_GUARD.match(line)
        if m and m.group(1) >= stamp:
            peak["samples"] += 1
            peak["footprint_gib"] = max(peak["footprint_gib"], float(m.group(2)))
            peak["compressor_gib"] = max(peak["compressor_gib"], float(m.group(4)))
            peak["swap_gib"] = max(peak["swap_gib"], float(m.group(5)))
    return peak


def post_json(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stream_chat(url: str, body: dict, timeout: float) -> tuple[str, str, float | None, dict, dict]:
    """Returns content, reasoning, seconds to first token, timings, last chunk."""
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    content, reasoning, timings, last = [], [], {}, {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            last = chunk
            if "timings" in chunk:
                timings = chunk["timings"]
            for ch in chunk.get("choices", []):
                d = ch.get("delta", {})
                c, rc = d.get("content") or "", d.get("reasoning_content") or ""
                if (c or rc) and ttft is None:
                    ttft = time.monotonic() - t0
                content.append(c)
                reasoning.append(rc)
    return "".join(content), "".join(reasoning), ttft, timings, last


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="loopback llama-server URL")
    ap.add_argument("--prefix-file", type=Path, required=True, help="UTF-8 text sent as the system message")
    ap.add_argument("--user", action="append", required=True, help="one user message per turn, repeatable")
    ap.add_argument("--server-log", type=Path, required=True, help="the server's stderr (direct I/O trace lines)")
    ap.add_argument("--guard-log", type=Path, required=True, help="the mem-guard log of the server's run")
    ap.add_argument("--out", type=Path, required=True, help="turns.json and private/ are written here")
    ap.add_argument("--max-tokens", type=int, default=300, help="reply length per turn (greedy)")
    ap.add_argument("--timeout-s", type=float, default=9000, help="per-request timeout; a cold 30k prefix takes ~95 min")
    args = ap.parse_args(argv)
    if not args.url.startswith("http://127.0.0.1:"):
        raise SystemExit("refusing a non-loopback url")

    prefix = args.prefix_file.read_text(encoding="utf-8")
    priv = args.out / "private"
    priv.mkdir(parents=True, exist_ok=True)
    props = json.loads(urllib.request.urlopen(args.url + "/props", timeout=30).read())
    tok = post_json(args.url + "/tokenize", {"content": prefix, "add_special": False}, 600)
    summary = {"prefix_sha256": sha(prefix), "prefix_chars": len(prefix),
               "prefix_tokens": len(tok["tokens"]), "max_tokens": args.max_tokens,
               "chat_template_sha256": sha(props.get("chat_template", "")),
               "server_n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"), "turns": []}
    (args.out / "turns.json").write_text(json.dumps(summary, indent=2) + "\n")

    messages = [{"role": "system", "content": prefix}]
    for k, user in enumerate(args.user, 1):
        messages.append({"role": "user", "content": user})
        body = {"messages": messages, "stream": True, "max_tokens": args.max_tokens, "temperature": 0,
                "seed": 1, "cache_prompt": True, "timings_per_token": False}
        b0 = last_trace_bytes(args.server_log) or 0
        t_wall0 = time.time()
        t0 = time.monotonic()
        content, reasoning, ttft, timings, _ = stream_chat(args.url, body, args.timeout_s)
        wall = time.monotonic() - t0
        time.sleep(0.5)
        b1 = last_trace_bytes(args.server_log) or 0
        (priv / f"turn{k}.user.txt").write_text(user)
        (priv / f"turn{k}.reply.txt").write_text(content)
        if reasoning:
            (priv / f"turn{k}.reasoning.txt").write_text(reasoning)
        row = {"turn": k, "user_sha256": sha(user), "reply_sha256": sha(content), "reply_chars": len(content),
               "reasoning_chars": len(reasoning), "ttft_s": ttft, "wall_s": round(wall, 3),
               "timings": timings, "direct_io_bytes": b1 - b0,
               "guard_peak": guard_peak_since(args.guard_log, t_wall0),
               "started_local": time.strftime("%H:%M:%S", time.localtime(t_wall0))}
        summary["turns"].append(row)
        (args.out / "turns.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k2: row[k2] for k2 in ("turn", "ttft_s", "wall_s", "direct_io_bytes")} |
                         {"prompt_n": timings.get("prompt_n"), "cache_n": timings.get("cache_n"),
                          "predicted_n": timings.get("predicted_n"),
                          "predicted_per_second": timings.get("predicted_per_second"),
                          "prompt_per_second": timings.get("prompt_per_second")}), flush=True)
        # send back exactly what the template re-renders: reasoning_content too, or the re-rendered history drops the
        # <think> text and the next turn is no longer an exact token append of the slot
        assistant = {"role": "assistant", "content": content}
        if reasoning:
            assistant["reasoning_content"] = reasoning
        messages.append(assistant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
