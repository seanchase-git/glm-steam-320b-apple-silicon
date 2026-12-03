# Why prefill is as slow as decode, and what might change it

**This file is mostly analysis.** Labels: **[measured]** in [results.md](results.md); **[source]** read in the fork
at `a70ed5c5` (line numbers checked against that commit); **[inferred]** reasoning or arithmetic, not tested.
Nothing here about larger prefill spans has been run: patch 0002, which would allow them, was never built.

## The observation **[measured]**

- A 425-token prompt read at **5.90 tok/s** with 2-token ubatches and **6.62 tok/s** with 28-token ubatches:
  14 times as many tokens per step bought 1.12 times the speed.
- The 30,361-token prompt read at **5.44 tok/s** (28-token ubatches): **93 minutes**, **59.39 TB** requested from
  the shard files, **1.96 GB per prompt token**. Decode reads about **1.34 to 1.39 GB per token**. Per token,
  prefill reads about as much as decode does, so it runs at about the same speed.
- In the 28-token cell the large-ubatch lookups hit only **25.71%** (14,319 hits, 41,365 misses), against 70 to 79%
  for decode. Over 15 full ubatches of 42 routed layers that is about **88 distinct experts per layer per ubatch**
  (out of 288, from 224 selections).

## Why: one routed layer of one ubatch **[source]**

1. **The router runs on the GPU, then the CPU needs its answer.** The expert-slot map is a host tensor, so the
   scheduler starts a new split at each routed layer (`src/llama-graph.cpp:2559-2561`). The cache's copy callback
   reads the selected expert ids back and synchronizes the backend (`src/llama-moe-cache.cpp:1327-1335`).
2. **Plan.** The CPU deduplicates the ids, keeps hits, and assigns slots to misses in a segmented LRU
   (`src/llama-moe-cache.cpp:333`).
3. **Read the misses.** For gate, up and down, consecutive experts going to consecutive slots are read together
   with `F_NOCACHE` reads by a pool of workers, in waves of up to 256 MiB of staging
   (`src/llama-moe-cache.cpp:581, 1154-1217`).
4. **Copy into the GPU banks.** `ggml_backend_tensor_set` copies each staged span into the bank
   (`src/llama-moe-cache.cpp:1181`). On this Mac the Metal buffers are shared memory (the log says
   `use shared buffers = true` **[measured]**), so this is a second CPU copy of the same bytes.
5. **Then the expert matmuls run**, and the next layer's router can start.

Nothing overlaps the missing-weight read of a layer with that layer's compute, and each layer waits for its own
router. A ubatch of N tokens needs, per layer, the union of its tokens' 8-expert selections. Larger N shares more
of each read across tokens, but at N=28 the union was still 88 of 288 experts per layer **[measured]**, and the
cache, sized for decode, evicts much of it before the next ubatch.

**[inferred]** Across the ~1,085 prompt ubatches of the 30k turn the trace averages 54.6 GB requested and 5.1 s
per ubatch. A linear fit of time on bytes over those intervals explains about half the variance (R² 0.47), so
bytes are a large part of the cost but not all of it. The trace counts bytes the loader requested; some may have
been served from RAM (residency during the run was not measured), and it cannot split the time between SSD, file
cache, the staging copy and GPU work.

## Why the batch cannot simply be made larger **[source]**

- **A hard cap of 32 tokens.** `llama_moe_cache::max_batch = 32` (`src/llama-moe-cache.h:16`). With direct I/O, a
  context with a larger `-ub` is refused at creation (`src/llama-context.cpp:552-553`), and a larger ubatch would not
  use the cache at all (`src/llama-moe-cache.cpp:1241`).
- **Pool capacity.** At creation every pool must hold the experts one ubatch can select in a layer,
  `min(8 × N, 288)` (`src/llama-moe-cache.cpp:1220-1230`). At 48 GiB the Q5_K pool has 237 slots, so capacity
  permits N ≤ 29. 28 was the largest successful ubatch tested; the run at 32 was refused by this check
  **[measured]**; 29 was not tried. At 64 GiB every pool has at least 317 slots, so only
  the 32 cap would refuse.
- **Metal's grouped expert matmul.** The faster `MUL_MAT_ID` kernel is chosen only when
  `ne00 >= 64 && ne02 <= 1024 && ne21 >= 32` (`ggml/src/ggml-metal/ggml-metal-common.cpp:44-50`). `ne21` is the
  number of tokens, so at N=28 every routed layer took the matrix-vector path. `ne02` is the expert dimension of
  the weight tensor, and the cache presents the **whole pool** as that dimension (`src/llama-moe-cache.cpp:773`).
  At 64 GiB and N ≥ 32 the Q6_K (848, 741) and Q5_K (317) pools would qualify (18 of 42 layers); the 24-layer Q4_K
  pool (2,546 slots; 1,909 at 48 GiB) never would.

## The span-cap idea and its byte budget **[inferred]**

If one ubatch could cover hundreds of tokens, each needed expert would be read once per ubatch instead of once per
28 tokens. Patch 0002 (`patches/experimental/`, **never built**) adds `LLAMA_MOE_CACHE_MAX_BATCH` to raise the cap
when every pool can hold a full layer, and splits large contiguous reads at 32 MiB so the read workers stay
parallel.

A pessimistic weight budget charges every routed expert of every layer once per span: the decoder's routed tensors
are 186.46 GB (186,459,881,472 bytes, from the GGUF tensor sizes).

| Span (tokens) | Sweeps for 30,361 tokens | Routed bytes | vs the measured 59.39 TB |
|---:|---:|---:|---:|
| 256 | 119 | 22.19 TB | 2.7× less |
| 512 | 60 | 11.19 TB | 5.3× less |
| 1,024 | 30 | 5.59 TB | 10.6× less |
| 2,048 | 15 | 2.80 TB | 21.2× less |

These are bytes only. At the measured 10.6 GB/s of requested bytes, 11.19 TB would be about 18 minutes; that is a
scale comparison, not a prediction. Compute grows with the span, so do the sparse-attention mask
(`(n_kv + n_sel) × N` entries, `src/models/glm5-next.cpp:1000-1003`) and the compute buffer (174 MiB at N=28 and
c=40,960 **[measured]**; scaling it linearly with N at the same context gives 174.01 MiB × 256 / 28 = 1,591 MiB
≈ 1.55 GiB at 256 and 174.01 MiB × 512 / 28 = 3,182 MiB ≈ 3.11 GiB at 512, an estimate that ignores any term that
grows faster than N or with a larger `-c`), and the 24 Q4_K layers would still miss the grouped kernel.

`harness/window.py` is the experiment that would test this: the same 3,584-token prompt at spans 512, 28, 256, 64
and 128 at a 64 GiB cache, recording prompt tok/s, bytes per prompt token, both hit-rate buckets, peak memory, the
per-layer timing split from patch 0002, and whether each span's generated text (up to 64 tokens: `-n 64` is a
maximum, and generation can stop earlier) is non-empty and byte-identical to the 28-token span's, with the first
differing byte if not. The cells run with `--no-display-prompt`; the driver then removes the only other things
`llama-completion` writes to stdout, the " [end of text]" notice and the final blank line
(`tools/completion/completion.cpp:928-929, 949` at the pinned commit), so a cell whose stdout holds only those, or
only whitespace, is not eligible. A cell with no recorded memory peak is not eligible either. It does not judge
coherence; a different span changes float summation order, so a difference is expected and has to be read by a
person. To use prebuilt binaries pass both `--completion-bin` and `--server-bin`; the build step is then skipped.
**It has not been run.**

## Decode

**[measured]** In the B3 cell (exact prefill/decode boundary) decode read 1.344 GB per token, median inter-token
time 197.1 ms. Fitting each decode interval's time against the bytes it requested:

| Trace | Intervals | Mean GB per token | Mean interval | Fit | R² |
|---|---:|---:|---:|---|---:|
| B3, 424-token prompt, after the prompt | 255 | 1.344 | 201.6 ms | 58.7 ms + 106.3 ms per GB | 0.951 |
| 30k server, first reply | 299 | 1.390 | 198.4 ms | 64.7 ms + 96.3 ms per GB | 0.981 |

About two thirds of each decode step goes with the bytes requested for missed experts.

**[inferred] Estimated ceiling for this engine path.** Extrapolating both fits to zero missed bytes gives 59 to
65 ms per token, **about 15 to 17 tok/s**, if every expert a token needed were already in the cache. No measured
token had zero misses, and the fixed per-layer router round trip remains even when everything hits, so treat it as
a planning number. The loose hardware bound is far above that: a token selects 8 of 288 experts in each routed
layer, 186.46 GB × 8/288 = 5.18 GB of expert weights; at the M5 Max's nominal ~614 GB/s memory bandwidth that is
8.4 ms, about 119 tok/s, before attention, shared experts and everything else. The routed experts (173.7 GiB) do
not fit in 128 GB, so on this machine the cache can hold at most part of the working set.
