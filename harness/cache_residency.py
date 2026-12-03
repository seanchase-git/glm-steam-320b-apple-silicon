#!/usr/bin/env python3
"""How much of each file is in the OS file cache right now (mincore), without reading or evicting anything.

    cache_residency.py <file> [<file> ...] [--json out.json]

Maps each file read-only (no page is touched, so nothing is faulted in) and asks the kernel which pages are
resident. Use it before and after a "cold" cell: direct I/O (F_NOCACHE) does not add pages to the cache but is
served from pages that are already there, so a cold number needs a low residency next to it.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import mmap
import os
import sys
from pathlib import Path

PROT_READ = 0x1
MAP_SHARED = 0x1
MINCORE_INCORE = 0x1
CHUNK = 1 << 30  # map 1 GiB at a time

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
MAP_FAILED = ctypes.c_void_p(-1).value


def residency(path: Path) -> dict:
    page = mmap.PAGESIZE
    size = path.stat().st_size
    resident = 0
    pages = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        off = 0
        while off < size:
            length = min(CHUNK, size - off)
            addr = _libc.mmap(None, length, PROT_READ, MAP_SHARED, fd, off)
            if addr in (None, MAP_FAILED):
                raise OSError(ctypes.get_errno(), f"mmap failed for {path} at {off}")
            try:
                n = (length + page - 1) // page
                vec = ctypes.create_string_buffer(n)
                if _libc.mincore(addr, length, vec) != 0:
                    raise OSError(ctypes.get_errno(), f"mincore failed for {path} at {off}")
                raw = vec.raw[:n]
                resident += sum(1 for b in raw if b & MINCORE_INCORE)
                pages += n
            finally:
                _libc.munmap(addr, length)
            off += length
    finally:
        os.close(fd)
    return {"file": str(path), "bytes": size, "page_size": page, "pages": pages, "resident_pages": resident,
            "resident_fraction": resident / pages if pages else 0.0,
            "resident_bytes_est": resident * page}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="files to inspect, e.g. the six model shards")
    ap.add_argument("--json", type=Path, help="also write the result as JSON here")
    args = ap.parse_args(argv)
    rows = [residency(p) for p in args.files]
    total = sum(r["bytes"] for r in rows)
    res = sum(r["resident_bytes_est"] for r in rows)
    out = {"files": rows, "total_bytes": total, "resident_bytes_est": res,
           "resident_fraction": res / total if total else 0.0}
    for r in rows:
        print(f"{r['resident_fraction']*100:6.2f}%  {r['resident_bytes_est']/1e9:8.2f} GB  {Path(r['file']).name}")
    print(f"{out['resident_fraction']*100:6.2f}%  {res/1e9:8.2f} GB  total of {total/1e9:.1f} GB")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
