#!/usr/bin/env python3
"""Control for server_turns.py: a turn pair through native /completion with explicit token arrays.

Request 1 continues a chat already in the slot (its prompt is the rendered chat history + a new user turn, so it
may replay from a context checkpoint). Request 2 is an exact token append: request 1's prompt ids + the ids it
generated (return_tokens) + the ids of one more user turn and the generation prompt. Request 2 therefore cannot
lose the slot to a template round trip; its time to first token is the clean "next turn" wait.

    server_token_turns.py --history <turns.json dir with private/> --prefix-file <prefix> --user "<a>" --user "<b>"
                          --server-log <stderr> --out <dir>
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


def post(url: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def last_trace_bytes(log: Path) -> int:
    v = 0
    with open(log, errors="replace") as f:
        for line in f:
            m = RE_TRACE.search(line)
            if m:
                v = int(m.group(2))
    return v


def tokenize(url: str, text: str) -> list[int]:
    return post(url + "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]


def completion(url: str, ids: list[int], n_predict: int, timeout: float) -> tuple[list[int], str, float | None, dict]:
    body = {"prompt": ids, "n_predict": n_predict, "temperature": 0, "seed": 1, "cache_prompt": True, "id_slot": 0,
            "return_tokens": True, "stream": True}
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft, toks, text, timings = None, [], [], {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = json.loads(line[5:].strip())
            if chunk.get("tokens") and ttft is None:
                ttft = time.monotonic() - t0
            toks += chunk.get("tokens") or []
            text.append(chunk.get("content") or "")
            if "timings" in chunk:
                timings = chunk["timings"]
            if chunk.get("stop"):
                break
    return toks, "".join(text), ttft, timings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="loopback llama-server URL")
    ap.add_argument("--history", type=Path, required=True, help="server_turns.py --out dir (private/turnN.*)")
    ap.add_argument("--prefix-file", type=Path, required=True, help="the same system prefix server_turns.py used")
    ap.add_argument("--user", action="append", required=True, help="exactly two")
    ap.add_argument("--server-log", type=Path, required=True, help="the server's stderr (direct I/O trace lines)")
    ap.add_argument("--out", type=Path, required=True, help="token-turns.json and private/ are written here")
    ap.add_argument("--n-predict", type=int, default=300, help="tokens per request (greedy)")
    ap.add_argument("--timeout-s", type=float, default=3600, help="per-request timeout")
    args = ap.parse_args(argv)
    if len(args.user) != 2 or not args.url.startswith("http://127.0.0.1:"):
        raise SystemExit("need exactly two --user and a loopback url")
    priv = args.out / "private"
    priv.mkdir(parents=True, exist_ok=True)

    messages = [{"role": "system", "content": args.prefix_file.read_text(encoding="utf-8")}]
    k = 1
    while (args.history / "private" / f"turn{k}.user.txt").exists():
        messages.append({"role": "user", "content": (args.history / "private" / f"turn{k}.user.txt").read_text()})
        messages.append({"role": "assistant",
                         "content": (args.history / "private" / f"turn{k}.reply.txt").read_text()})
        k += 1
    rendered1 = post(args.url + "/apply-template", {"messages": messages + [{"role": "user", "content": args.user[0]}]})["prompt"]
    ids1 = tokenize(args.url, rendered1)
    # the user turn + generation prompt alone: render a one-message chat and keep it from the user tag on
    lone = post(args.url + "/apply-template", {"messages": [{"role": "user", "content": args.user[1]}]})["prompt"]
    tail = lone[lone.index("<|user|>"):]
    ids_tail = tokenize(args.url, tail)

    rows = []
    b0 = last_trace_bytes(args.server_log)
    t = time.monotonic()
    gen1, text1, ttft1, tim1 = completion(args.url, ids1, args.n_predict, args.timeout_s)
    rows.append({"request": 1, "kind": "chat history re-rendered + new user turn", "prompt_ids": len(ids1),
                 "generated_ids": len(gen1), "ttft_s": ttft1, "wall_s": round(time.monotonic() - t, 3),
                 "timings": tim1, "direct_io_bytes": last_trace_bytes(args.server_log) - b0})
    (priv / "req1.reply.txt").write_text(text1)

    ids2 = ids1 + gen1 + ids_tail
    b0 = last_trace_bytes(args.server_log)
    t = time.monotonic()
    gen2, text2, ttft2, tim2 = completion(args.url, ids2, args.n_predict, args.timeout_s)
    rows.append({"request": 2, "kind": "exact token append: req1 prompt + req1 generated + new user turn",
                 "prompt_ids": len(ids2), "appended_ids": len(ids_tail), "generated_ids": len(gen2),
                 "ttft_s": ttft2, "wall_s": round(time.monotonic() - t, 3), "timings": tim2,
                 "direct_io_bytes": last_trace_bytes(args.server_log) - b0})
    (priv / "req2.reply.txt").write_text(text2)
    (priv / "tail.txt").write_text(tail)
    out = {"tail_sha256": hashlib.sha256(tail.encode()).hexdigest(),
           "user_sha256": [hashlib.sha256(u.encode()).hexdigest() for u in args.user], "requests": rows}
    (args.out / "token-turns.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in rows:
        tm = r["timings"]
        print(json.dumps({"request": r["request"], "ttft_s": r["ttft_s"], "wall_s": r["wall_s"],
                          "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
                          "predicted_n": tm.get("predicted_n"), "bytes": r["direct_io_bytes"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
