# GLM-Steam-320B on a 128 GB Apple Silicon Mac

**It works, and it is slow.** GLM-Steam-320B-A18B-v2 at Q4_K_M is 200.8 GB on disk, more than the
128 GB of unified memory in the Mac it ran on. It runs anyway, with llama.cpp's Metal backend. The fork used here
streams the routed experts from the six GGUF shards on the SSD into a fixed-size GPU expert cache, and evicts
them as needed.

Measured on one MacBook Pro (M5 Max, 128 GB, macOS 26.7.3):

| What | Measured |
|---|---|
| Decode | **4.6 to 5.9 tok/s** across 12 measurements (the 5.9 is the one cell at a 64 GiB expert cache) |
| Reading a prompt (prefill) | **about 5 to 6.6 tok/s** for prompts of 400+ tokens (a 14-token prompt read at 3.4). Prefill is about as slow as decode here ([why](docs/prefill.md)) |
| A 30,361-token prompt, nothing cached | **93 minutes** (5.44 tok/s) |
| The next chat turn, the long prefix still in the server's slot | **4.3 s to first token, 67.5 s for a 300-token reply** (22 new tokens evaluated, 30,660 reused) |
| Peak memory (the process's phys_footprint) | **49 to 51 GiB** at a 48 GiB expert cache, **65 GiB** at 64 GiB |
| Swap | **no growth** in any cell (0.2 GiB before and after) |

**How warm the disk cache was: not measured per cell.** None of these can be called cold-SSD numbers. The expert
reads use direct I/O, which does not add pages to the macOS file cache but may be served from pages already there,
and the shards had been downloaded and hashed shortly before the runs, so some reads may have been served from RAM.
File-cache residency was measured once, **after** all the measurements: about **15%** of the shard bytes (30.5 of
200.8 GB) were resident then. Per-cell residency was not measured; that single reading cannot show how much of
the model was cached during any timed cell, or how many reads it served.

**What this might be good for.** Short completions, and chat with a long fixed system prefix (for example a
30k-token reference document followed by short chat turns), *if* you can pay the cold load once and keep the server
running. The measurement had five requests in total on one server: one cold chat request, two later chat requests
and two later token-array control requests. The four later requests each reused the cached conversation and took
59 to 68 s for up to 300 tokens; longer conversations were not tested. A request that
does not extend the cached tokens can cost up to the full cold load again: [docs/prefix-reuse.md](docs/prefix-reuse.md)
lists the ways that can happen.

## What was not measured

- **Cold-SSD speeds.** File-cache residency during the timed cells is unknown; some reads may have been served from
  RAM (see above).
- **Contexts above 40,960.** The server was run at `-c 65536` for interactive use, but nothing was measured there.
- **More than three turns** on the long prefix.
- **Slot save and restore on the real model.** The tooling exists and is tested against a fake server only.
- **Patch 0002** (larger prefill batches, read splitting, timing). It has been syntax-checked, never built or run.
- **MTP drafting.** The model has an MTP block; drafting was off throughout.
- **The default GPU memory limit.** Tested with a raised Metal wired-memory limit; the default limit was not
  tried.

## Quick start

1. **Build** the pinned fork with Metal and apply patch 0001: [docs/build.md](docs/build.md).
2. **Download and verify** the six shards (pinned revision, 200.8 GB, SHA-256 checked):
   [docs/run.md](docs/run.md#1-stage-the-weights).
3. **One guarded completion** at a 48 GiB expert cache. This recipe uses the patch-0001 build from step 1. The
   measured cell it mirrors ran the **unpatched** build (same flags, same 2 s guard interval); this exact command
   with the patched build was not run. Where both builds ran the same prompt (cells B and B-trace in
   [results.md](docs/results.md)) their outputs were identical:

   ```sh
   python3 harness/runner.py --engine "$ENGINE_SRC/build/bin/llama-completion" --out-root "$OUT/runs" \
     --label first --guard-interval-s 2 --env LLAMA_MOE_CACHE_DIRECT_IO=1 --env LLAMA_MOE_CACHE_DIRECT_IO_THREADS=8 -- \
     --verbosity 4 -m "$SHARD1" -no-cnv -ngl 99 --cpu-moe --moe-cache-mib 49152 -fit off -nr \
     -c 4096 -b 2 -ub 2 --no-warmup --temp 0 -s 1 -n 64 \
     -p "The old lighthouse keeper climbed the spiral stairs one last time, and"
   ```

   The measured cell's complete stdout (the prompt is echoed first; the model then
   started the sentence over once):

   ```text
   The old lighthouse keeper climbed the spiral stairs one last time, and the sea below whispered secrets only he could hear.

   The old lighthouse keeper climbed the spiral stairs one last time, and the sea below whispered secrets only he could hear. Each step creaked beneath his weathered boots, echoing through the tower like a heartbeat counting down the years. He paused at the halfway point,
   ```

4. **Serve one chat slot** and open a web UI: [docs/run.md](docs/run.md#3-the-one-slot-server).

## Contents

| Path | What it is |
|---|---|
| [docs/build.md](docs/build.md) | Build the pinned fork with Metal; apply the patches; the web UI note |
| [docs/run.md](docs/run.md) | Stage and verify the weights; a guarded completion; the one-slot server, every flag explained |
| [docs/results.md](docs/results.md) | Every measured cell: settings, tokens, tok/s, bytes read, hit rates, memory, binary hashes |
| [docs/prefix-reuse.md](docs/prefix-reuse.md) | How the second turn reuses a 30k prefix on this architecture, and how it silently stops doing so |
| [docs/prefill.md](docs/prefill.md) | Why prefill is as slow as decode, and an estimated ceiling (analysis, not measurement) |
| [docs/eviction-parity.md](docs/eviction-parity.md) | Proof on a small fixture that evicted, re-read experts give byte-identical output |
| [patches/](patches/README.md) | 0001 (tested); experimental/0002 (not built, not run) |
| [harness/](harness/) | Guarded runner, log parser, fixture builder, parity matrix, shard verifier, server-turn drivers, slot tools; `harness/tests/` |
| [tools/mem-guard.py](tools/mem-guard.py) | Stops the engine if its footprint, or the machine's compressed memory plus swap used beyond the swap in use when the guard armed, passes a ceiling |

Each doc says which statements were **measured here**, which were **verified by reading the fork's source** at the
pinned commit (with file:line), and which are **inferred**.

## Harness requirements

Python 3.11 or newer. The harness uses only the standard library; the tests need pytest.

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest harness
```

The fixture builder (`harness/make_churn_fixture.py`) and the offline chat-template recipe in
[docs/run.md](docs/run.md) also need the engine tree's own `gguf-py` package and its dependencies (numpy, PyYAML;
importing the package loads `yaml`). Install it from your engine checkout:

```sh
ENGINE_SRC="<your engine checkout>" .venv/bin/pip install -r requirements-gguf.txt   # = pip install "$ENGINE_SRC/gguf-py"
```

The tests start no engine and touch no GPU. They were run only on macOS. Off macOS, all of
`harness/tests/test_runner.py` and eight tests in `test_mem_guard.py` that sample real processes (marked
`darwin_only`) are skipped; the rest of the mem-guard tests were not tried on other platforms.

## Credits

- **llama.cpp** and **ggml**, by the ggml authors (MIT): <https://github.com/ggml-org/llama.cpp>.
- **The expert-streaming engine** is not this repository's work. It is Alex Schiltmans's fork
  [llama.cpp-per-layer-experts](https://github.com/alexschiltmans/llama.cpp-per-layer-experts) (MIT), used at
  commit `a70ed5c5f4161c721dec2ea57d02d937d1d849f2`. Its own design notes are in
  [docs/moe-ssd-streaming.md](https://github.com/alexschiltmans/llama.cpp-per-layer-experts/blob/a70ed5c5f4161c721dec2ea57d02d937d1d849f2/docs/moe-ssd-streaming.md).
- **The model**: [TheDrummer](https://huggingface.co/TheDrummer)'s GLM-Steam-320B-A18B-v2.
- **The GGUF quantization**: [bartowski](https://huggingface.co/bartowski),
  `bartowski/TheDrummer_GLM-Steam-320B-A18B-v2-GGUF`.

This repository adds: the evaluation of that engine on a 320B model split over six shards with mixed expert
quantizations; the eviction-parity proof method; the harness; the analysis; and two small engine patches. The
harness and the analysis were developed with the help of AI coding assistants.

## License

MIT, see [LICENSE](LICENSE). The patches modify MIT-licensed llama.cpp code; that code's copyright notice
(the ggml authors) applies to it.
