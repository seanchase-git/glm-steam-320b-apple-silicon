"""The shard verifier accepts only the pinned revision's six files with exact sizes and LFS SHA-256."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_weights as vw  # noqa: E402


def entry(name: str, data: bytes) -> dict:
    return {"rfilename": f"{vw.STEM}/{name}", "size": len(data), "lfs": {"sha256": hashlib.sha256(data).hexdigest()}}


def test_verify_reports_missing_wrong_size_mismatch_and_ok(tmp_path):
    d = tmp_path / vw.STEM
    d.mkdir()
    (d / "a.gguf").write_bytes(b"aaaa")
    (d / "b.gguf").write_bytes(b"bb")
    (d / "c.gguf").write_bytes(b"cccX")
    rows = vw.verify([entry("a.gguf", b"aaaa"), entry("b.gguf", b"bbbb"), entry("c.gguf", b"cccc"),
                      entry("d.gguf", b"d")], tmp_path)
    assert [(r["ok"], r["reason"]) for r in rows] == [
        (True, ""), (False, "size 2"), (False, "sha256 mismatch"), (False, "missing")]


def test_the_shipped_manifest_is_the_pinned_six_shards():
    import json
    entries = vw.expected_entries(json.loads(vw.DEFAULT_MANIFEST.read_text()))
    assert len(entries) == 6 and sum(e["size"] for e in entries) == vw.EXPECTED_TOTAL
    assert all(len(e["lfs"]["sha256"]) == 64 for e in entries)


def test_manifest_for_another_revision_or_file_set_is_refused():
    with pytest.raises(SystemExit, match="revision"):
        vw.expected_entries({"sha": "0" * 40, "siblings": []})
    with pytest.raises(SystemExit, match="lists 1 files"):
        vw.expected_entries({"sha": vw.REVISION, "siblings": [entry("x.gguf", b"x")]})
