# Eviction parity: evicted and re-read experts give byte-identical output

**Question.** When the expert cache is too small and experts are evicted and later read back from the GGUF files
(with direct I/O, with one layer's expert tensors in different shards, in mixed K-quant formats), is the output exactly what the model gives
with every expert resident?

**Answer [measured]: yes, in 16 of 16 runs on a synthetic fixture built to force churn.** Every streamed run wrote
byte-identical output to the resident run, thousands of evicted experts were read back, and the eviction trace
proved each read-back followed an eviction of that same expert.

A real 320B model is too big to run resident on this Mac, so the proof uses a small model of the same
architecture, with the same code paths. On the real model, the stdout of the unpatched build (trace off), the
patched build (trace on) and the 64 GiB cache matched for one 425-token prompt ([results.md](results.md)); that
is not a resident comparison.

## The fixture

Built by `harness/make_churn_fixture.py` with tools from the engine tree (patch 0001 adds only the size overrides):

1. `test-llama-archs -a '^glm5-next$' -s 20260 -d 0.3` saves the fork's GLM5-Next test model with random F32
   weights, resized by `TEST_ARCHS_GLM5_*`: n_embd 256, n_ff 512, 5 layers (layer 0 dense, layers 1 to 4 MoE),
   **32 experts with 4 used per token**, n_ctx 1024. The stock test model has 2 experts with 2 used, where nothing
   can be evicted, and n_embd 128, too narrow for K-quants.
2. `llama-quantize --pure` to Q8_0, with the routed experts overridden so the cache has to manage three tensor
   layouts, one shared by two layers:

   | Layer | gate / up / down |
   |---|---|
   | 1 and 4 | Q4_K / Q4_K / Q6_K |
   | 2 | Q4_K / Q4_K / Q4_K |
   | 3 | Q5_K / Q5_K / Q6_K |

3. `llama-gguf-split --split-max-tensors 40` makes a six-shard copy. The splitter assigns whole tensors to
   shards; the builder checks that at least one layer's gate, up and down expert tensors sit in different shards
   and refuses otherwise. Here that is true of layers 2 and 3.

The weight standard deviation is 0.3, not the 0.1 the stock test uses: at 0.1 the router picks nearly the same
experts for every token (99% hits, one reload in 300 tokens) and nothing churns.

**The recorded matrix used a different seed and different prompts from the ones this repository ships.**
`make_churn_fixture.py` defaults to seed 20260 and `churn_matrix.py` to two new prompts, so a rerun builds a
different fixture and produces different outputs, hit counts and eviction counts. It is not a bit-for-bit
reproduction of the table below; it is the same test. The recorded fixture and output hashes are therefore not
published. What carries over is the method and the pass criterion: every streamed arm byte-identical to the
resident arm, with verified reloads.

## The matrix

`harness/churn_matrix.py`: 2 layouts (single file, six shards) × 2 prompts × 4 arms = **16 runs**, each through
`harness/runner.py` under the memory guard. Greedy, seed 1, 400 tokens with `--ignore-eos`, `-c 1024 -b 2 -ub 2`,
`-ngl 99 -fit off -nr --no-warmup`.

| Arm | Engine | Expert placement |
|---|---|---|
| resident | patch 0001 | every expert on the GPU, no cache: **the reference** |
| stream-9 | patch 0001 | `--cpu-moe --moe-cache-mib 9`, direct I/O, eviction and bytes traces |
| stream-16 | patch 0001 | `--cpu-moe --moe-cache-mib 16`, the same traces |
| stream-9-orig | unpatched | as stream-9 without the eviction trace: compares the unpatched build's stdout and counters with the patched build's |

Every output is compared byte for byte with the resident single-file output for the same prompt. A run counts
only if it completed, its log parsed completely (`harness/evidence.py` refuses truncated logs), and, for the
traced arms, at least one reload was verified.

## Results **[measured]**

All 16 runs completed, and each streamed run's output was byte-identical to the resident output for its prompt.
P1 and P2 are the two recorded prompts (not included). The counts below are identical for the single-file and six-shard layouts except the bytes read, which differ slightly
because each file is page-aligned on its own.

| Prompt | Arm | Cache slots per pool (of 32 experts) | Hits / misses (hit rate) | Fills | Evictions | Reloads (all verified) | Distinct experts evicted / reloaded (of 128) | Bytes read (single / split) |
|---|---|---|---|---:|---:|---:|---:|---|
| P1 | stream-9 | 17 / 8 / 8 | 4,393 / 2,118 (67.47%) | 2,118 | 2,085 | 2,038 | 79 / 77 | 645.8 / 646.2 MB |
| P1 | stream-16 | 31 / 15 / 15 | 6,190 / 321 (95.07%) | 321 | 260 | 241 | 61 / 57 | 97.0 / 97.3 MB |
| P2 | stream-9 | 17 / 8 / 8 | 5,883 / 666 (89.83%) | 666 | 633 | 587 | 77 / 71 | 202.6 / 202.6 MB |
| P2 | stream-16 | 31 / 15 / 15 | 6,394 / 155 (97.63%) | 155 | 94 | 76 | 47 / 39 | 46.4 / 46.5 MB |

For each prompt and layout, the stream-9-orig arm (unpatched engine) wrote the same stdout as stream-9 (patched,
trace on) and recorded the same hit and miss counts and bytes read. That is all this comparison shows about patch
0001: matching stdout and matching recorded counters for these tested arms. Each reload is checked by the parser: a fill marked as a reload must follow
an eviction of the same (layer, expert) in the log, a fresh fill must not, and the per-event counts must add up to
the engine's own totals and equal the cache's miss count.

**Prompts.** The recorded runs used two short English sentences that are not included. `churn_matrix.py` ships
two different, generic sentences. The prompts only need to drive the router; the fixture's vocabulary is
synthetic, so any short text works.

## Rerun it

Needs the engine built twice (with and without patch 0001, tests enabled; [build.md](build.md)) and the engine
tree's `gguf-py` with its dependencies (`ENGINE_SRC=... pip install -r requirements-gguf.txt`). Each run took one to two seconds here; the matrix runs them under an 8 GiB footprint guard.

```sh
python3 harness/make_churn_fixture.py --engine-src "$ENGINE_SRC" --out "$OUT/fixture"
python3 harness/churn_matrix.py \
  --engine "$ENGINE_SRC/build/bin/llama-completion" \
  --orig-engine "$UNPATCHED_SRC/build/bin/llama-completion" \
  --orig-engine-sha256 "$(shasum -a 256 "$UNPATCHED_SRC/build/bin/llama-completion" | cut -d' ' -f1)" \
  --fixture-manifest "$OUT/fixture/fixture-manifest.json" --out-root "$OUT/parity"
```

`$OUT/parity/matrix-summary.json` has `"all_ok": true` only if every run completed, parsed, and matched; the script
exits 0 only then. A mismatch is reported with the first differing byte and is not retried.
