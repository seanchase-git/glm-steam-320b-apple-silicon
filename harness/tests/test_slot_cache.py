"""slot_cache.py against a fake llama-server that models the fork's slot bookkeeping.

The fake keeps one slot: a token list and a "decoded" count. A completion reuses the common prefix with the slot
(cache_n), evaluates the rest (prompt_n), and pushes generated tokens except the last sampled one, as the fork does.
Save writes the slot to a file; restore reads it into a fresh fake (the restarted server).
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slot_cache as sc  # noqa: E402

USER = 9001
ASSIST = 9002


def tok(text: str) -> list[int]:
    out, i = [], 0
    while i < len(text):
        if text.startswith("<|user|>", i):
            out.append(USER)
            i += 8
        elif text.startswith("<|assistant|>", i):
            out.append(ASSIST)
            i += 13
        else:
            out.append(ord(text[i]))
            i += 1
    return out


class Fake:
    def __init__(self, save_dir: Path, log: Path, *, reprocess=False, drift=False, wrong_save=False) -> None:
        self.slot: list[int] = []
        self.save_dir = save_dir
        self.log = log
        self.reprocess = reprocess      # behave like a server that lost the state: full reprocess
        self.drift = drift              # generate different tokens after a restore
        self.wrong_save = wrong_save    # keep the sampled token in the slot (the bug the prime must avoid)
        self.restored = False

    def complete(self, ids: list[int], n_predict: int):
        n_past = 0
        while n_past < min(len(ids), len(self.slot)) and ids[n_past] == self.slot[n_past]:
            n_past += 1
        if n_past == len(ids):
            n_past -= 1
        if self.reprocess and n_past:
            with open(self.log, "a") as f:
                f.write("slot forcing full prompt re-processing due to lack of cache data\n")
            n_past = 0
        gen = [(sum(ids) + k + (7 if self.drift and self.restored else 0)) % 50 + 100 for k in range(n_predict)]
        keep = gen if self.wrong_save else gen[:-1]
        self.slot = ids + keep
        return gen, {"cache_n": n_past, "prompt_n": len(ids) - n_past, "predicted_n": n_predict}


def serve(fake: Fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                return self._json({"tokens": tok(body["content"])})
            if self.path == "/apply-template":
                sys_, user = body["messages"][0]["content"], body["messages"][1]["content"]
                return self._json({"prompt": f"[gMASK]<sop><|system|>{sys_}<|user|>{user}<|assistant|>"})
            if self.path == "/completion":
                gen, tm = fake.complete(body["prompt"], body["n_predict"])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for g in gen:
                    self.wfile.write(f"data: {json.dumps({'tokens': [g], 'content': chr(g)})}\n\n".encode())
                self.wfile.write(f"data: {json.dumps({'stop': True, 'timings': tm})}\n\n".encode())
                return
            if self.path == "/slots/0?action=save":
                p = fake.save_dir / body["filename"]
                p.write_text(json.dumps(fake.slot))
                return self._json({"n_saved": len(fake.slot), "n_written": p.stat().st_size,
                                   "timings": {"save_ms": 1.0}})
            if self.path == "/slots/0?action=restore":
                p = fake.save_dir / body["filename"]
                fake.slot = json.loads(p.read_text())
                fake.restored = True
                return self._json({"n_restored": len(fake.slot), "n_read": p.stat().st_size,
                                   "timings": {"restore_ms": 1.0}})
            self.send_response(404)
            self.end_headers()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


PREFIX = "a long fixed system prefix " * 5


@pytest.fixture
def env(tmp_path):
    save = tmp_path / "slots"
    save.mkdir()
    log = tmp_path / "server.log"
    log.write_text("")
    started = []

    def start(**kw):
        fake = Fake(save, log, **kw)
        httpd, url = serve(fake)
        started.append(httpd)
        return fake, sc.Server(url, timeout=10)

    yield save, log, start
    for h in started:
        h.shutdown()


def cold_then_restored(env, **restored_kw):
    save, log, start = env
    _, live = start()
    anchor = sc.anchor_ids(live, PREFIX, None)
    saved = sc.prime_save(live, anchor["ids"], save, "prefix.slot", {"engine": "x"})
    ref = sc.turn(live, PREFIX, anchor["ids"], "hello", 5, log)
    fresh_fake, fresh = start(**restored_kw)      # the restarted server
    rest = sc.restore(fresh, save, "prefix.slot")
    after = sc.turn(fresh, PREFIX, anchor["ids"], "hello", 5, log)
    return anchor, saved, ref, rest, after


def test_anchor_is_the_text_before_the_first_user_tag(env):
    _, _, start = env
    _, srv = start()
    a = sc.anchor_ids(srv, PREFIX, None)
    assert a["n_tokens"] == len(tok("[gMASK]<sop><|system|>" + PREFIX)) and a["next_id"] == USER


def test_anchor_must_match_the_offline_tokenization(env):
    _, _, start = env
    _, srv = start()
    good = tok("[gMASK]<sop><|system|>" + PREFIX)
    assert sc.anchor_ids(srv, PREFIX, good)["matches_offline"]
    with pytest.raises(sc.Refused, match="differs from the offline anchor"):
        sc.anchor_ids(srv, PREFIX, good[:-1] + [0])


def test_prime_save_records_size_hash_and_boundary_count(env):
    save, _, start = env
    _, srv = start()
    a = sc.anchor_ids(srv, PREFIX, None)
    res = sc.prime_save(srv, a["ids"], save, "s.slot", {"engine_sha256": "abc"})
    assert res["n_saved"] == a["n_tokens"] and res["bytes"] == (save / "s.slot").stat().st_size
    assert res["sha256"] == sc.sha256_file(save / "s.slot") and res["engine_sha256"] == "abc"
    assert json.loads((save / "s.slot.manifest.json").read_text())["n_saved"] == a["n_tokens"]
    with pytest.raises(sc.Refused, match="overwrite"):
        sc.prime_save(srv, a["ids"], save, "s.slot", {})


def test_prime_that_keeps_the_sampled_token_is_refused(env):
    save, _, start = env
    _, srv = start(wrong_save=True)
    a = sc.anchor_ids(srv, PREFIX, None)
    with pytest.raises(sc.Refused, match="saved .* tokens, the anchor has"):
        sc.prime_save(srv, a["ids"], save, "s.slot", {})


def test_prime_on_a_warm_slot_is_refused(env):
    save, _, start = env
    _, srv = start()
    a = sc.anchor_ids(srv, PREFIX, None)
    srv.completion(a["ids"] + [1, 2], 1)
    with pytest.raises(sc.Refused, match="not a cold load"):
        sc.prime_save(srv, a["ids"], save, "s.slot", {})


def test_restore_then_turn_is_exact_and_appends_only_new_tokens(env, tmp_path):
    anchor, saved, ref, rest, after = cold_then_restored(env)
    assert rest["n_restored"] == saved["n_saved"]
    assert after["timings"]["cache_n"] == anchor["n_tokens"] and after["timings"]["prompt_n"] == after["new_ids"]
    assert rest["anchor_ids_sha256"] == saved["anchor_ids_sha256"] == after["anchor_ids_sha256"]
    v = sc.check(ref, after, rest)
    assert v["verdict"] == "restored-exact", v["reasons"]


def test_full_reprocess_after_restore_is_not_reported_as_restored(env):
    _, _, ref, _, after = cold_then_restored(env, reprocess=True)
    v = sc.check(ref, after)
    assert v["verdict"] == "not-restored-exact"
    assert any("cache_n" in r for r in v["reasons"]) and any("reprocess" in r for r in v["reasons"])


def test_different_tokens_after_restore_are_not_exact(env):
    _, _, ref, _, after = cold_then_restored(env, drift=True)
    v = sc.check(ref, after)
    assert v["verdict"] == "not-restored-exact" and any("generated ids differ" in r for r in v["reasons"])


DIGESTS = {"prompt_ids_sha256": "p" * 64, "anchor_ids_sha256": "a" * 64}


def test_checkpoint_replay_in_the_log_is_not_a_clean_restore():
    ref = {"prompt_ids": 10, "generated_ids": [1, 2], **DIGESTS}
    after = {"anchor_n": 8, "new_ids": 2, "prompt_ids": 10, "generated_ids": [1, 2],
             "timings": {"cache_n": 8, "prompt_n": 2}, **DIGESTS,
             "log": {"available": True, "restored_checkpoint": 1, "full_reprocess": 0}}
    v = sc.check(ref, after)
    assert v["verdict"] == "not-restored-exact" and v["reasons"] == ["1 checkpoint restore(s) in the log"]
    after["log"] = {"available": False}
    assert any("not available" in r for r in sc.check(ref, after)["reasons"])


def test_restore_refuses_a_tampered_file_or_a_count_mismatch(env):
    save, _, start = env
    _, srv = start()
    a = sc.anchor_ids(srv, PREFIX, None)
    sc.prime_save(srv, a["ids"], save, "s.slot", {})
    man = save / "s.slot.manifest.json"
    m = json.loads(man.read_text())
    m["n_saved"] += 1
    man.write_text(json.dumps(m))
    with pytest.raises(sc.Refused, match="restored .* tokens"):
        sc.restore(srv, save, "s.slot")
    (save / "s.slot").write_text("[1]")
    with pytest.raises(sc.Refused, match="SHA-256"):
        sc.restore(srv, save, "s.slot")


def test_non_loopback_url_is_refused():
    with pytest.raises(sc.Refused):
        sc.Server("http://llama-server.invalid:8080")


def test_restore_refuses_a_manifest_for_another_model(env):
    save, _, start = env
    _, srv = start()
    a = sc.anchor_ids(srv, PREFIX, None)
    sc.prime_save(srv, a["ids"], save, "s.slot", {"model": "steam.gguf"})
    assert sc.restore(srv, save, "s.slot", {"model": "steam.gguf"})["n_restored"] == a["n_tokens"]
    with pytest.raises(sc.Refused, match="manifest model"):
        sc.restore(srv, save, "s.slot", {"model": "other.gguf"})


def test_save_records_the_hash_of_the_server_binary_and_restore_rechecks_it(env, tmp_path):
    save, _, start = env
    _, srv = start()
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"server build one")
    a = sc.anchor_ids(srv, PREFIX, None)
    saved = sc.prime_save(srv, a["ids"], save, "s.slot", {"model": "m.gguf"}, server_bin=exe)
    assert saved["server_sha256"] == sc.sha256_file(exe)
    assert sc.restore(srv, save, "s.slot", {"model": "m.gguf"}, server_bin=exe)["n_restored"] == a["n_tokens"]
    other = tmp_path / "other-server"
    other.write_bytes(b"server build two")
    with pytest.raises(sc.Refused, match="manifest server_sha256"):
        sc.restore(srv, save, "s.slot", server_bin=other)


def test_a_missing_server_binary_refuses_save_and_restore(env, tmp_path):
    save, _, start = env
    _, srv = start()
    a = sc.anchor_ids(srv, PREFIX, None)
    with pytest.raises(sc.Refused, match="not found"):
        sc.prime_save(srv, a["ids"], save, "s.slot", {}, server_bin=tmp_path / "nope")
    assert not (save / "s.slot").exists()
    sc.prime_save(srv, a["ids"], save, "s.slot", {}, server_bin=None)
    with pytest.raises(sc.Refused, match="not found"):
        sc.restore(srv, save, "s.slot", server_bin=tmp_path / "nope")


def test_empty_or_stringified_none_identity_values_are_refused(env):
    save, _, start = env
    _, srv = start()
    a = sc.anchor_ids(srv, PREFIX, None)
    with pytest.raises(sc.Refused, match="no value"):
        sc.prime_save(srv, a["ids"], save, "s.slot", {"server_sha256": "None"})
    sc.prime_save(srv, a["ids"], save, "s.slot", {"model": "m.gguf"})
    with pytest.raises(sc.Refused, match="no value"):
        sc.restore(srv, save, "s.slot", {"model": ""})
    with pytest.raises(sc.Refused, match="manifest has no"):
        sc.restore(srv, save, "s.slot", {"ctx": "65536"})


def test_cli_requires_the_server_binary_for_save_and_restore(tmp_path):
    for cmd in (["prime-save", "--anchor", "a", "--save-dir", "d", "--filename", "f", "--out", "o"],
                ["restore", "--save-dir", "d", "--filename", "f", "--out", "o"]):
        with pytest.raises(SystemExit):
            sc.main(cmd)


def test_same_length_different_token_ids_are_not_restored_exact():
    ok_log = {"available": True, "restored_checkpoint": 0, "full_reprocess": 0}
    ref = {"prompt_ids": 10, "generated_ids": [1, 2], **DIGESTS}
    after = {"anchor_n": 8, "new_ids": 2, "prompt_ids": 10, "generated_ids": [1, 2], "log": ok_log,
             "timings": {"cache_n": 8, "prompt_n": 2}, **DIGESTS}
    rest = {"anchor_ids_sha256": "a" * 64, "n_restored": 8}
    assert sc.check(ref, after, rest)["verdict"] == "restored-exact"
    other_prompt = dict(after, prompt_ids_sha256="q" * 64)              # same count, different ids
    v = sc.check(ref, other_prompt, rest)
    assert v["verdict"] == "not-restored-exact" and any("different token sequences" in r for r in v["reasons"])
    other_anchor = dict(after, anchor_ids_sha256="b" * 64)
    assert sc.check(ref, other_anchor, rest)["verdict"] == "not-restored-exact"
    v = sc.check(ref, after, {"anchor_ids_sha256": "c" * 64, "n_restored": 8})   # slot saved from other ids
    assert v["verdict"] == "not-restored-exact" and any("saved from a different" in r for r in v["reasons"])
    no_digest = {k: v for k, v in after.items() if k != "prompt_ids_sha256"}
    assert sc.check(ref, no_digest, rest)["verdict"] == "not-restored-exact"


def test_restore_after_a_different_prefix_of_equal_length_is_not_exact(env):
    save, log, start = env
    _, live = start()
    a1 = sc.anchor_ids(live, "x" * 40, None)
    sc.prime_save(live, a1["ids"], save, "one.slot", {})
    a2 = sc.anchor_ids(live, "y" * 40, None)                            # same token count, different ids
    assert a2["n_tokens"] == a1["n_tokens"] and a2["ids"] != a1["ids"]
    _, fresh = start()
    ref = sc.turn(fresh, "y" * 40, a2["ids"], "hello", 5, log)
    _, fresh2 = start()
    rest = sc.restore(fresh2, save, "one.slot")                        # the slot holds the "x" prefix
    after = sc.turn(fresh2, "y" * 40, a2["ids"], "hello", 5, log)
    v = sc.check(ref, after, rest)
    assert v["verdict"] == "not-restored-exact" and any("saved from a different" in r for r in v["reasons"])
