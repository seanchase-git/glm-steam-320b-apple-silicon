"""cache_residency reports a sane fraction and never reads the file."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cache_residency as cr  # noqa: E402


def test_a_file_just_written_and_read_is_resident(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"x" * (3 * cr.mmap.PAGESIZE + 5))
    p.read_bytes()
    r = cr.residency(p)
    assert r["pages"] == 4 and r["bytes"] == p.stat().st_size
    assert 0.0 <= r["resident_fraction"] <= 1.0 and r["resident_pages"] == 4


def test_cli_writes_totals(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"y" * 100)
    out = tmp_path / "o.json"
    assert cr.main([str(p), "--json", str(out)]) == 0
    assert '"total_bytes": 100' in out.read_text()
