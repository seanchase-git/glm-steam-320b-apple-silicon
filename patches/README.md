# Patches

Both apply to the fork [llama.cpp-per-layer-experts](https://github.com/alexschiltmans/llama.cpp-per-layer-experts)
at commit `a70ed5c5f4161c721dec2ea57d02d937d1d849f2` (MIT, the ggml authors). Apply with `git apply` from the
engine tree; see [docs/build.md](../docs/build.md).

| File | Status | What it changes |
|---|---|---|
| `0001-eviction-trace-and-fixture-shape.diff` | **Tested, within limits.** Built here. With its trace on, its `llama-completion` wrote the same output as the unpatched build on the real model for one 425-token prompt (docs/results.md, cells B vs B trace and B2 trace), and its streamed fixture runs matched the resident output, as did the unpatched build's (docs/eviction-parity.md). It was never compared with its trace off. Its `llama-server` ran every server measurement, with no unpatched counterpart. | `src/llama-moe-cache.cpp`: `LLAMA_MOE_CACHE_EVICT_TRACE=1`, an opt-in log line per expert fill and eviction plus per-group totals at teardown. Off by default; with it off, the planner still records which expert each fill evicted and the trace's counters are allocated. `tests/test-llama-archs.cpp`: `TEST_ARCHS_GLM5_*` environment overrides for the size of the GLM5-Next test model, used only to build the churn fixture (unset keeps the stock shape). |
| `experimental/0002-span-cap-read-split-timing.diff` | **NOT built and NOT run.** Applies on top of 0001. Only syntax-checked (`clang++ -fsyntax-only` on the two changed .cpp files). | `LLAMA_MOE_CACHE_MAX_BATCH` (32 to 4096, direct I/O only) raises the fork's 32-token ubatch cap for the expert cache; when set, contiguous reads are split at 32 MiB. `LLAMA_MOE_CACHE_TIMING=1` logs per-layer wall time of ID readback, planning, reads and `tensor_set`. Unset, it still reads the clock around reads and uploads and keeps per-layer timing counters, and keeps the stock 32 cap. |
