#!/usr/bin/env python3
"""Verify the staged GLM-Steam shards against the pinned Hugging Face manifest.

    verify_weights.py --weights $MODEL_DIR --out $OUT/verification.json [--manifest <file>]

$MODEL_DIR is the --local-dir given to `hf download` (it holds the TheDrummer_..._Q4_K_M/ folder). The manifest is
the `?blobs=true` API answer for revision edf3dfdf9e97855a2875c5a5c56be7ceb4797c4c; a filtered copy ships in
harness/data/ and is the default. Every
`<stem>/*.gguf` entry must exist locally with the exact size and LFS SHA-256. Sizes are checked first (cheap), the
hash only for files of the right size. Exit 0 only when all six match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "data" / "q4_k_m-manifest-edf3dfdf.json"

REVISION = "edf3dfdf9e97855a2875c5a5c56be7ceb4797c4c"
STEM = "TheDrummer_GLM-Steam-320B-A18B-v2-Q4_K_M"
EXPECTED_FILES = 6
EXPECTED_TOTAL = 200_828_233_248


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_entries(manifest: dict) -> list[dict]:
    if manifest.get("sha") != REVISION:
        raise SystemExit(f"manifest is for revision {manifest.get('sha')}, not {REVISION}")
    entries = [s for s in manifest.get("siblings", [])
               if s["rfilename"].startswith(STEM + "/") and s["rfilename"].endswith(".gguf")]
    if len(entries) != EXPECTED_FILES or sum(e["size"] for e in entries) != EXPECTED_TOTAL:
        raise SystemExit(f"manifest lists {len(entries)} files / {sum(e['size'] for e in entries)} bytes, "
                         f"expected {EXPECTED_FILES} / {EXPECTED_TOTAL}")
    return sorted(entries, key=lambda e: e["rfilename"])


def verify(entries: list[dict], weights: Path, hash_fn=sha256_file) -> list[dict]:
    rows = []
    for e in entries:
        p = weights / e["rfilename"]
        row = {"file": e["rfilename"], "expected_size": e["size"], "expected_sha256": e["lfs"]["sha256"]}
        if not p.is_file():
            row.update(ok=False, reason="missing")
        elif p.stat().st_size != e["size"]:
            row.update(ok=False, reason=f"size {p.stat().st_size}", size=p.stat().st_size)
        else:
            t = time.monotonic()
            digest = hash_fn(p)
            row.update(size=e["size"], sha256=digest, hash_s=round(time.monotonic() - t, 1),
                       ok=digest == e["lfs"]["sha256"], reason="" if digest == e["lfs"]["sha256"] else "sha256 mismatch")
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                    help="HF API answer (?blobs=true) for the pinned revision; default: the shipped copy")
    ap.add_argument("--weights", type=Path, required=True, help="the hf download --local-dir")
    ap.add_argument("--out", type=Path, required=True, help="JSON report to write")
    args = ap.parse_args(argv)
    entries = expected_entries(json.loads(args.manifest.read_text()))
    rows = verify(entries, args.weights)
    ok = all(r["ok"] for r in rows)
    report = {"revision": REVISION, "weights": str(args.weights), "all_ok": ok,
              "total_bytes": EXPECTED_TOTAL, "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "files": rows}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for r in rows:
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['file']} {r.get('reason', '')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
