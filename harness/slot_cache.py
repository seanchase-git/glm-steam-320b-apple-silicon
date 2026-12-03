#!/usr/bin/env python3
"""Load a long fixed prefix once, save the server slot at the prefix boundary, restore it after a restart.

NOT RUN on the 320B model: everything here is tested only against a fake server (harness/tests/test_slot_cache.py).

Subcommands (one llama-server, one slot, `--slot-save-path` set; all on 127.0.0.1):

  anchor      Render [system=prefix, user=<probe>] with the server's own template, cut the text before the first
              `<|user|>`, tokenize it, and (optionally) require it to equal the ids tokenized offline.
  prime-save  Send exactly the anchor ids through native /completion with n_predict 1 (the sampled token is never
              fed back, so the slot ends AT the boundary), then POST /slots/0?action=save. Records the slot's token
              count, file size, SHA-256 and wall times, and writes <file>.manifest.json beside the slot file.
  restore     POST /slots/0?action=restore; refuses unless n_restored equals the manifest's token count.
  turn        Anchor ids + one rendered user turn through native /completion (greedy, return_tokens, streamed):
              time to first token, timings (cache_n = reused, prompt_n = evaluated), generated ids, and the server
              log lines this request wrote about checkpoints or full reprocessing.
  check       Compare a turn after restore with the same turn run on the live cold-loaded slot. "restored-exact"
              needs: the same prompt token sequence (SHA-256 of the ids, not only the count); an anchor equal to the
              sequence the slot file was saved from (from the `restore` result); identical generated ids;
              cache_n == saved token count; prompt_n == only the new tokens; no checkpoint restore and no
              full-reprocess line in the log. Anything else is reported with reasons.

Why the boundary and the counts should be exact (read in the fork's source at a70ed5c5,
tools/server/server-context.cpp; not yet confirmed on the real model): the slot's token list gets a sampled token
only when that token is put in a batch (line 582), so a 1-token prime leaves N tokens and N decoded positions. A
later prompt that shares those N tokens and adds more gives n_past = N; the hybrid cache's pos_min is the larger
of the two caches' (src/llama-memory-hybrid.cpp:172-175) and the recurrent state ends at N-1 < N = pos_min_thold
(3788-3795), so no checkpoint is searched (3847) and only the new tokens are evaluated. The one off-by-one is a
prompt EQUAL to the cached tokens (3910-3914: n_past-- to produce logits), which then needs a checkpoint at N-1;
this tool never sends one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

USER_TAG = "<|user|>"
LOG_RESTORED_CKPT = "restored context checkpoint"
LOG_FULL_REPROCESS = "forcing full prompt re-processing"
LOG_ERASED_CKPT = "erased invalidated context checkpoint"
PROBE = "⁣probe⁣"


class Refused(Exception):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def ids_digest(ids: list[int]) -> str:
    """SHA-256 of a token id sequence (its JSON form). Written only to the user's local manifest and result files."""
    return sha256_bytes(json.dumps(ids).encode())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Server:
    def __init__(self, url: str, timeout: float = 36000) -> None:
        if not url.startswith("http://127.0.0.1:"):
            raise Refused("refusing a non-loopback url")
        self.url = url.rstrip("/")
        self.timeout = timeout

    def post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def tokenize(self, text: str) -> list[int]:
        return self.post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    def render(self, messages: list[dict]) -> str:
        return self.post("/apply-template", {"messages": messages})["prompt"]

    def completion(self, ids: list[int], n_predict: int) -> dict:
        """Streamed native completion; returns ttft, wall, generated ids, text, timings."""
        body = {"prompt": ids, "n_predict": n_predict, "temperature": 0, "seed": 1, "cache_prompt": True,
                "id_slot": 0, "return_tokens": True, "stream": True}
        req = urllib.request.Request(self.url + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.monotonic()
        ttft, toks, text, timings = None, [], [], {}
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("tokens") and ttft is None:
                    ttft = time.monotonic() - t0
                toks += chunk.get("tokens") or []
                text.append(chunk.get("content") or "")
                if "timings" in chunk:
                    timings = chunk["timings"]
                if chunk.get("stop"):
                    break
        return {"ttft_s": ttft, "wall_s": round(time.monotonic() - t0, 3), "generated_ids": toks,
                "text": "".join(text), "timings": timings}


def log_offset(log: Path | None) -> int:
    return log.stat().st_size if log and log.exists() else 0


def log_events_since(log: Path | None, offset: int) -> dict:
    if not log or not log.exists():
        return {"available": False}
    with open(log, "rb") as f:
        f.seek(offset)
        text = f.read().decode("utf-8", "replace")
    return {"available": True,
            "restored_checkpoint": text.count(LOG_RESTORED_CKPT),
            "full_reprocess": text.count(LOG_FULL_REPROCESS),
            "erased_checkpoint": text.count(LOG_ERASED_CKPT)}


def anchor_ids(srv: Server, prefix: str, offline: list[int] | None) -> dict:
    rendered = srv.render([{"role": "system", "content": prefix}, {"role": "user", "content": PROBE}])
    cut = rendered.find(USER_TAG)
    if cut < 0:
        raise Refused("the rendered template has no <|user|> tag")
    if rendered.count(prefix) != 1 or rendered.find(prefix) > cut:
        raise Refused("the prefix is not rendered verbatim before the first user tag")
    head = rendered[:cut]
    ids = srv.tokenize(head)
    full = srv.tokenize(rendered)
    if full[:len(ids)] != ids:
        raise Refused("the anchor ids are not a prefix of the rendered chat: the boundary would not append cleanly")
    res = {"n_tokens": len(ids), "ids_sha256": sha256_bytes(json.dumps(ids).encode()),
           "head_chars": len(head), "head_before_prefix": head[:head.find(prefix)], "ids": ids,
           "next_id": full[len(ids)] if len(full) > len(ids) else None}
    if offline is not None:
        res["matches_offline"] = offline == ids
        if offline != ids:
            first = next((i for i, (a, b) in enumerate(zip(offline, ids)) if a != b), min(len(offline), len(ids)))
            raise Refused(f"server anchor ({len(ids)} ids) differs from the offline anchor ({len(offline)} ids) "
                          f"at index {first}")
    return res


def binary_identity(path: Path | None) -> str:
    """SHA-256 of the server binary actually in use, hashed now. Refuses when there is no readable binary, so an
    absent or stale value can never stand in for an identity."""
    if path is None:
        raise Refused("no server binary given: its hash is part of the slot file's identity")
    try:
        if not Path(path).is_file():
            raise Refused(f"server binary not found: {path}")
        return sha256_file(Path(path))
    except OSError as e:
        raise Refused(f"cannot hash the server binary {path}: {e}")


def _check_identity_values(values: dict, what: str) -> None:
    for k, v in values.items():
        if not k or v is None or str(v).strip() in ("", "None", "null"):
            raise Refused(f"{what} {k!r} has no value; refusing to record or check an empty identity")


def prime_save(srv: Server, ids: list[int], save_dir: Path, filename: str, manifest_extra: dict,
               server_bin: Path | None = None) -> dict:
    """Prime the anchor and save the slot. With server_bin, its SHA-256 is computed now and recorded as server_sha256
    (the CLI always passes it)."""
    if "/" in filename or not filename:
        raise Refused("filename must be a bare name inside --slot-save-path")
    _check_identity_values(manifest_extra, "manifest field")
    if server_bin is not None:
        manifest_extra = {**manifest_extra, "server_sha256": binary_identity(server_bin)}
    path = save_dir / filename
    if path.exists():
        raise Refused(f"refusing to overwrite {path}")
    t = time.monotonic()
    prime = srv.completion(ids, 1)
    tm = prime["timings"]
    if tm.get("cache_n", 0) != 0 or tm.get("prompt_n") != len(ids):
        raise Refused(f"the prime was not a cold load of exactly the anchor: cache_n={tm.get('cache_n')} "
                      f"prompt_n={tm.get('prompt_n')} anchor={len(ids)}")
    t_save = time.monotonic()
    saved = srv.post("/slots/0?action=save", {"filename": filename})
    save_wall = time.monotonic() - t_save
    if saved.get("n_saved") != len(ids):
        raise Refused(f"the slot saved {saved.get('n_saved')} tokens, the anchor has {len(ids)}: the sampled token "
                      f"or a stale prompt is in the slot")
    if not path.is_file():
        raise Refused(f"the server reported a save but {path} is missing")
    res = {"file": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path),
           "n_saved": saved["n_saved"], "n_written": saved.get("n_written"),
           "save_ms": (saved.get("timings") or {}).get("save_ms"), "save_wall_s": round(save_wall, 3),
           "prime_wall_s": round(t_save - t, 3), "prime_timings": tm,
           "anchor_ids_sha256": ids_digest(ids), **manifest_extra}
    if res["bytes"] != saved.get("n_written"):
        res["note"] = f"file size {res['bytes']} != n_written {saved.get('n_written')}"
    Path(str(path) + ".manifest.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def restore(srv: Server, save_dir: Path, filename: str, expect: dict | None = None,
            server_bin: Path | None = None) -> dict:
    """Restore a saved slot. Checks the file's SHA-256, the restored token count, and every field in `expect`.
    With server_bin, the binary is hashed now and must equal the manifest's server_sha256 (the CLI always passes it).
    Nothing else about the model or server is checked: pass what must match in `expect`."""
    path = save_dir / filename
    expect = dict(expect or {})
    _check_identity_values(expect, "expected field")
    if server_bin is not None:
        expect["server_sha256"] = binary_identity(server_bin)
    man_path = Path(str(path) + ".manifest.json")
    if not path.is_file() or not man_path.is_file():
        raise Refused(f"missing slot file or its manifest: {path}")
    man = json.loads(man_path.read_text())
    if sha256_file(path) != man["sha256"]:
        raise Refused("slot file SHA-256 differs from its manifest")
    # the file itself names no model (llama_state_seq_save_file writes no arch string): a model with the same
    # tensor shapes would load it silently, so the manifest's identity must match what this server runs
    for k, v in expect.items():
        if k not in man:
            raise Refused(f"manifest has no {k}: cannot check it")
        if str(man.get(k)) != str(v):
            raise Refused(f"manifest {k} = {man.get(k)!r}, this server has {v!r}")
    t = time.monotonic()
    r = srv.post("/slots/0?action=restore", {"filename": filename})
    res = {"n_restored": r.get("n_restored"), "n_read": r.get("n_read"),
           "restore_ms": (r.get("timings") or {}).get("restore_ms"), "restore_wall_s": round(time.monotonic() - t, 3),
           "expected_tokens": man["n_saved"], "file_bytes": path.stat().st_size,
           # digest of the token ids that were primed and saved, from the manifest written at save time; the slot
           # file's SHA-256 matched that manifest above, so these are the ids now in the slot
           "anchor_ids_sha256": man.get("anchor_ids_sha256")}
    if not res["anchor_ids_sha256"]:
        raise Refused("the manifest has no anchor_ids_sha256: cannot tie the restored slot to a token sequence")
    if res["n_restored"] != man["n_saved"]:
        raise Refused(f"restored {res['n_restored']} tokens, the manifest saved {man['n_saved']}")
    return res


def turn(srv: Server, prefix: str, anchor: list[int], user: str, n_predict: int, log: Path | None) -> dict:
    rendered = srv.render([{"role": "system", "content": prefix}, {"role": "user", "content": user}])
    ids = srv.tokenize(rendered)
    if ids[:len(anchor)] != anchor:
        raise Refused("this turn's rendered prompt does not start with the anchor ids")
    off = log_offset(log)
    r = srv.completion(ids, n_predict)
    r.update({"prompt_ids": len(ids), "new_ids": len(ids) - len(anchor), "anchor_n": len(anchor),
              "prompt_ids_sha256": ids_digest(ids), "anchor_ids_sha256": ids_digest(anchor),
              "user_sha256": sha256_bytes(user.encode()), "log": log_events_since(log, off)})
    return r


def check(reference: dict, restored: dict, restore_res: dict | None = None) -> dict:
    """Verdict for a turn after restore against the same turn on the live slot. Token sequences are compared by
    digest, not only by count: two prompts of equal length are not the same prompt. With restore_res (the output of
    `restore`; the CLI requires it), the turn's anchor must be the token sequence the restored slot file was saved
    from, and its length must equal the restored token count."""
    reasons = []
    for name, d in (("reference", reference), ("restored", restored)):
        for k in ("prompt_ids_sha256", "anchor_ids_sha256"):
            if not d.get(k):
                reasons.append(f"the {name} turn has no {k}: cannot compare token sequences")
    if reference.get("anchor_ids_sha256") != restored.get("anchor_ids_sha256"):
        reasons.append("the two turns used different anchor token sequences")
    if reference.get("prompt_ids_sha256") != restored.get("prompt_ids_sha256"):
        reasons.append("the two turns sent different token sequences")
    if restore_res is not None:
        if restore_res.get("anchor_ids_sha256") != restored.get("anchor_ids_sha256"):
            reasons.append("the restored slot was saved from a different token sequence than this turn's anchor")
        if restore_res.get("n_restored") != restored.get("anchor_n"):
            reasons.append(f"restored {restore_res.get('n_restored')} tokens, the turn's anchor has "
                           f"{restored.get('anchor_n')}")
    n, new = restored["anchor_n"], restored["new_ids"]
    tm = restored.get("timings") or {}
    if tm.get("cache_n") != n:
        reasons.append(f"cache_n {tm.get('cache_n')} != saved tokens {n}")
    if tm.get("prompt_n") != new:
        reasons.append(f"prompt_n {tm.get('prompt_n')} != new tokens {new}")
    lg = restored.get("log") or {}
    if not lg.get("available"):
        reasons.append("server log not available: cannot rule out a checkpoint replay or full reprocess")
    else:
        if lg.get("restored_checkpoint"):
            reasons.append(f"{lg['restored_checkpoint']} checkpoint restore(s) in the log")
        if lg.get("full_reprocess"):
            reasons.append("full prompt reprocess in the log")
    if reference.get("prompt_ids") != restored.get("prompt_ids"):
        reasons.append("the two turns did not send the same number of prompt tokens")
    a, b = reference.get("generated_ids") or [], restored.get("generated_ids") or []
    if a != b:
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        reasons.append(f"generated ids differ from the live-slot turn at index {i} ({len(a)} vs {len(b)} ids)")
    if not a:
        reasons.append("the reference turn generated nothing")
    return {"verdict": "restored-exact" if not reasons else "not-restored-exact", "reasons": reasons,
            "ttft_s": restored.get("ttft_s"), "reference_ttft_s": reference.get("ttft_s")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="loopback llama-server URL")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("anchor", help="token ids of the rendered text before the first user tag")
    a.add_argument("--prefix-file", type=Path, required=True, help="UTF-8 system prefix")
    a.add_argument("--offline-ids", type=Path, help="llama-tokenize --ids output of the same head text")
    a.add_argument("--out", type=Path, required=True, help="anchor JSON (holds the ids)")
    p = sub.add_parser("prime-save", help="evaluate exactly the anchor, then save the slot")
    p.add_argument("--anchor", type=Path, required=True, help="output of `anchor`")
    p.add_argument("--save-dir", type=Path, required=True, help="the server's --slot-save-path")
    p.add_argument("--filename", required=True, help="bare file name inside --save-dir")
    p.add_argument("--server-bin", type=Path, required=True,
                   help="the llama-server binary this server runs; hashed now and recorded as server_sha256")
    p.add_argument("--meta", action="append", default=[], help="KEY=VALUE recorded in the manifest")
    p.add_argument("--out", type=Path, required=True, help="result JSON")
    r = sub.add_parser("restore", help="restore a saved slot and check its manifest")
    r.add_argument("--save-dir", type=Path, required=True, help="the server's --slot-save-path")
    r.add_argument("--filename", required=True, help="bare file name inside --save-dir")
    r.add_argument("--server-bin", type=Path, required=True,
                   help="the llama-server binary this server runs; hashed now, must equal the manifest's server_sha256")
    r.add_argument("--expect", action="append", default=[], help="KEY=VALUE the manifest must hold")
    r.add_argument("--out", type=Path, required=True, help="result JSON")
    t = sub.add_parser("turn", help="anchor + one user turn, greedy, timed")
    t.add_argument("--prefix-file", type=Path, required=True, help="the same prefix the anchor was made from")
    t.add_argument("--anchor", type=Path, required=True, help="output of `anchor`")
    t.add_argument("--user", required=True, help="the user message")
    t.add_argument("--n-predict", type=int, default=300, help="tokens to generate")
    t.add_argument("--server-log", type=Path, help="server stderr; needed by `check` to rule out a replay")
    t.add_argument("--out", type=Path, required=True, help="result JSON (holds generated ids and text)")
    c = sub.add_parser("check", help="compare a turn after restore with the same turn on the live slot")
    c.add_argument("--reference", type=Path, required=True, help="`turn` output on the live, cold-loaded slot")
    c.add_argument("--restored", type=Path, required=True, help="`turn` output after `restore`")
    c.add_argument("--restore-result", type=Path, required=True,
                   help="`restore` output: ties the restored slot's saved token sequence to the turn")
    c.add_argument("--out", type=Path, required=True, help="verdict JSON")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "check":
            res = check(json.loads(args.reference.read_text()), json.loads(args.restored.read_text()),
                        json.loads(args.restore_result.read_text()))
            args.out.write_text(json.dumps(res, indent=2) + "\n")
            print(json.dumps(res))
            return 0 if res["verdict"] == "restored-exact" else 1
        srv = Server(args.url)
        if args.cmd == "anchor":
            offline = None
            if args.offline_ids:
                import ast
                offline = ast.literal_eval(args.offline_ids.read_text().strip())
            res = anchor_ids(srv, args.prefix_file.read_text(encoding="utf-8"), offline)
        elif args.cmd == "prime-save":
            ids = json.loads(args.anchor.read_text())["ids"]
            extra = {}
            for kv in args.meta:
                k, sep, v = kv.partition("=")
                if not sep:
                    raise Refused(f"--meta expects KEY=VALUE, got {kv!r}")
                extra[k] = v
            res = prime_save(srv, ids, args.save_dir, args.filename, extra, server_bin=args.server_bin)
        elif args.cmd == "restore":
            expect = {}
            for kv in args.expect:
                k, sep, v = kv.partition("=")
                if not sep:
                    raise Refused(f"--expect expects KEY=VALUE, got {kv!r}")
                expect[k] = v
            res = restore(srv, args.save_dir, args.filename, expect, server_bin=args.server_bin)
        else:
            ids = json.loads(args.anchor.read_text())["ids"]
            res = turn(srv, args.prefix_file.read_text(encoding="utf-8"), ids, args.user, args.n_predict,
                       args.server_log)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    summary = {k: v for k, v in res.items() if k not in ("ids", "generated_ids", "text", "head_before_prefix")}
    print(json.dumps(summary)[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
