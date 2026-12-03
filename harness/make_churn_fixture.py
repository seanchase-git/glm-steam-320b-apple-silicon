#!/usr/bin/env python3
"""Build the churn-forcing GLM5-Next fixture (synthetic weights, mixed K-quant routed experts).

    make_churn_fixture.py --engine-src $ENGINE_SRC --out $OUT/fixture

How the fixture is made, end to end (every step is a tool from the engine tree built with
patches/0001-eviction-trace-and-fixture-shape.diff and -DLLAMA_BUILD_TESTS=ON, see docs/build.md):

1. `test-llama-archs -a '^glm5-next$' -s SEED -d STDEV -o DIR` saves the fork's GLM5-Next test model with F32
   weights drawn from N(0, STDEV), keyed on tensor name and SEED. Patch 0001 only adds environment overrides for
   the shape (TEST_ARCHS_GLM5_*), because the stock test model has 2 experts with 2 used (no eviction is
   possible) and n_embd 128 (K-quants need rows that are a multiple of 256).
2. `llama-quantize --pure` to Q8_0 with per-tensor overrides for the routed experts, so the four MoE layers hold
   Q4_K, Q5_K and Q6_K expert tensors in three cache layouts, one of them shared by two layers.
3. `llama-gguf-split --split --split-max-tensors N` cuts the quantized file into shards; the script checks that
   at least one layer's gate/up/down expert tensors sit in different shards (the splitter assigns whole tensors to
   shards) and refuses the layout otherwise.

Writes DIR/fixture-manifest.json with the commands, the shape, the tensor types and the SHA-256 of every file.
Run with an interpreter that has the engine tree's gguf-py dependencies installed (requirements-gguf.txt: numpy and
PyYAML among them; importing the gguf package loads yaml). gguf-py itself is loaded from --engine-src by path.
The recorded fixture in docs/eviction-parity.md used stdev 0.3 and a different seed; the default seed here is arbitrary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# routed-expert quantization per MoE layer (layer 0 is the dense lead layer); layers 1 and 4 share a layout
EXPERT_TYPES: dict[int, dict[str, str]] = {
    1: {"gate": "q4_K", "up": "q4_K", "down": "q6_K"},
    2: {"gate": "q4_K", "up": "q4_K", "down": "q4_K"},
    3: {"gate": "q5_K", "up": "q5_K", "down": "q6_K"},
    4: {"gate": "q4_K", "up": "q4_K", "down": "q6_K"},
}

SHAPE = {
    "TEST_ARCHS_GLM5_N_EMBD": 256,
    "TEST_ARCHS_GLM5_N_FF": 512,
    "TEST_ARCHS_GLM5_N_LAYER": 5,
    "TEST_ARCHS_GLM5_N_EXPERT": 32,
    "TEST_ARCHS_GLM5_N_EXPERT_USED": 4,
    "TEST_ARCHS_GLM5_N_CTX": 1024,
}

EXPS_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], log: Path, env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    with open(log, "w") as out:
        rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=cwd).returncode
    if rc != 0:
        raise SystemExit(f"command failed (rc={rc}), see {log}: {' '.join(cmd)}")


def load_gguf_reader(engine_src: Path):
    sys.path.insert(0, str(engine_src / "gguf-py"))
    from gguf import GGUFReader  # noqa: PLC0415 (path set above)
    return GGUFReader


def tensor_types(reader_cls, path: Path) -> list[tuple[str, str]]:
    r = reader_cls(str(path))
    return [(t.name, t.tensor_type.name) for t in r.tensors]


def straddling_layers(shard_tensors: list[list[str]]) -> list[int]:
    """Layers whose routed-expert tensors are spread over more than one shard."""
    where: dict[int, set[int]] = {}
    for i, names in enumerate(shard_tensors):
        for n in names:
            m = EXPS_RE.match(n)
            if m:
                where.setdefault(int(m.group(1)), set()).add(i)
    return sorted(il for il, shards in where.items() if len(shards) > 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine-src", type=Path, required=True,
                    help="engine source tree with patch 0001 applied and test-llama-archs, llama-quantize, "
                         "llama-gguf-split built in build/bin")
    ap.add_argument("--out", type=Path, required=True, help="new, empty output directory")
    ap.add_argument("--seed", type=int, default=20260, help="weight seed (any integer)")
    ap.add_argument("--stdev", type=float, default=0.3,
                    help="weight stdev; 0.1 (upstream) routes almost the same experts every token, 0.3 churns")
    ap.add_argument("--split-max-tensors", type=int, default=40,
                    help="tensors per shard; the build refuses a layout where no layer has its gate/up/down in different shards")
    args = ap.parse_args(argv)

    bin_dir = args.engine_src / "build" / "bin"
    for tool in ("test-llama-archs", "llama-quantize", "llama-gguf-split"):
        if not (bin_dir / tool).is_file():
            raise SystemExit(f"missing {bin_dir / tool}")
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing: {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, **{k: str(v) for k, v in SHAPE.items()})
    gen_cmd = [str(bin_dir / "test-llama-archs"), "-a", "^glm5-next$", "-s", str(args.seed), "-d", str(args.stdev),
               "-o", str(out)]
    run(gen_cmd, out / "gen.log", env=env)
    f32 = out / "glm5-next-moe.gguf"
    if not f32.is_file():
        raise SystemExit(f"generator wrote no {f32}")

    single = out / "single" / "churn.gguf"
    single.parent.mkdir()
    quant_cmd = [str(bin_dir / "llama-quantize"), "--pure"]
    for il, parts in EXPERT_TYPES.items():
        for part, qt in parts.items():
            quant_cmd += ["--tensor-type", rf"blk\.{il}\.ffn_{part}_exps={qt.lower()}"]
    quant_cmd += [str(f32), str(single), "Q8_0"]
    run(quant_cmd, out / "quantize.log")

    GGUFReader = load_gguf_reader(args.engine_src)
    types = dict(tensor_types(GGUFReader, single))
    for il, parts in EXPERT_TYPES.items():
        for part, qt in parts.items():
            name = f"blk.{il}.ffn_{part}_exps.weight"
            if types.get(name, "").lower() != qt.lower():
                raise SystemExit(f"{name}: expected {qt}, file has {types.get(name)}")

    split_dir = out / "split"
    split_dir.mkdir()
    split_cmd = [str(bin_dir / "llama-gguf-split"), "--split", "--split-max-tensors", str(args.split_max_tensors),
                 str(single), str(split_dir / "churn")]
    run(split_cmd, out / "split.log")
    shards = sorted(split_dir.glob("churn-*-of-*.gguf"))
    if len(shards) < 2:
        raise SystemExit(f"split produced {len(shards)} shard(s)")
    shard_tensors = [[n for n, _ in tensor_types(GGUFReader, s)] for s in shards]
    straddle = straddling_layers(shard_tensors)
    if not straddle:
        raise SystemExit(f"no layer has its gate/up/down expert tensors in different shards with --split-max-tensors "
                         f"{args.split_max_tensors}; pick another value")

    # the F32 intermediate is 270 MB and not an input of any run; the manifest keeps its hash
    f32_sha = sha256_file(f32)
    f32.unlink()

    counts: dict[str, int] = {}
    for parts in EXPERT_TYPES.values():
        for qt in parts.values():
            counts[qt] = counts.get(qt, 0) + 1
    manifest = {
        "generator": "test-llama-archs save_models (glm5-next, MoE) + llama-quantize --pure + llama-gguf-split",
        "seed": args.seed,
        "stdev": args.stdev,
        "shape_env": SHAPE,
        "expert_types": {str(k): v for k, v in EXPERT_TYPES.items()},
        "expert_tensor_counts": counts,
        "commands": {"generate": gen_cmd, "quantize": quant_cmd, "split": split_cmd},
        "f32_intermediate_sha256": f32_sha,
        "engine_tools_sha256": {t: sha256_file(bin_dir / t)
                                for t in ("test-llama-archs", "llama-quantize", "llama-gguf-split")},
        "single": {"path": str(single), "sha256": sha256_file(single), "bytes": single.stat().st_size},
        "split": {
            "first": str(shards[0]),
            "shards": [{"path": str(s), "sha256": sha256_file(s), "bytes": s.stat().st_size,
                        "expert_tensors": [n for n in names if EXPS_RE.match(n)]}
                       for s, names in zip(shards, shard_tensors)],
            "straddling_layers": straddle,
        },
    }
    (out / "fixture-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"single": manifest["single"]["sha256"], "shards": len(shards), "straddling_layers": straddle}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
