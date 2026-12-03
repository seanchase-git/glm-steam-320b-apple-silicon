# Results

Everything in this file was **measured here** unless a line says otherwise. All runs: 2026-12-02, one machine.

## Machine and inputs

| | |
|---|---|
| Machine | MacBook Pro, M5 Max, 128 GB unified memory, internal SSD |
| OS | macOS 26.7.3 |
| Metal | Tested with a raised Metal wired-memory limit; the default limit was not tried |
| Model | `bartowski/TheDrummer_GLM-Steam-320B-A18B-v2-GGUF`, revision `edf3dfdf9e97855a2875c5a5c56be7ceb4797c4c`, Q4_K_M, six shards, 200,828,233,248 bytes, every SHA-256 verified ([run.md](run.md#1-stage-the-weights)) |
| Expert cache, 48 GiB setting | `--moe-cache-mib 49152`: 49,113.81 MiB of cache for 177,822 MiB of routed experts (27.6%), four pools: 8 layers Q6_K-down 635 slots, 24 layers Q4_K 1,909, 7 layers Q6_K-down 556, 3 layers Q5_K-down 237 |
| Expert cache, 64 GiB setting | `--moe-cache-mib 65536`: 65,506.50 MiB (36.8%); pools 848 / 2,546 / 741 / 317 slots |
| Engine | fork `alexschiltmans/llama.cpp-per-layer-experts` at `a70ed5c5`, Release, Metal, embedded Metal library, shared libs |
| Binaries | unpatched `llama-completion` `073703a0...a111ef`; patch-0001 `llama-completion` `83982e6c...364ae1`; patch-0001 `llama-server` `5a8e19fb...f7d08b` (full hashes in [build.md](build.md#binary-hashes-on-this-machine)) |
| Guard | `tools/mem-guard.py` on the engine pid: footprint < 100 GiB, displaced (compressor + swap beyond the arm-time floor) < 16 GiB, 2 s samples (0.5 s for the fixture) |

**Was it cold? Not known per cell.** The expert reads use direct I/O (`F_NOCACHE`): they do not add pages to the
macOS file cache, but they may be served from pages that are already there, so some reads may have been served
from RAM. The shards had been written and hashed
shortly before the runs. Residency was measured **once, after all the measurements**: `harness/cache_residency.py`
(mincore; it reads nothing) found **15.2% of the shard bytes resident (30.5 of 200.8 GB)**, shard 6 at 100%,
shard 5 at 46%, the other four at 4 to 8%. Nobody measured residency before or during the runs, so this reading
cannot say how warm any particular timed cell was, and per-cell residency was not measured. There is no cold-SSD
number.

**Not measured:** contexts above 40,960 tokens (a 65,536-token server was used interactively, unmeasured); more
than three turns on the long prefix; slot save/restore on this model; patch 0002 (never built); MTP drafting
(off throughout); throughput with the trace variables off vs on in matched long cells (the 425-token cells below
are the only matched pair).

## CLI cells (`llama-completion`)

Common flags: `--verbosity 4 -no-cnv -ngl 99 --cpu-moe -fit off -nr -c 4096 --no-warmup --temp 0 -s 1`, direct
I/O with 8 threads. "Trace" cells add `LLAMA_MOE_CACHE_EVICT_TRACE=1 LLAMA_MOE_CACHE_DIRECT_IO_TRACE=1`.
Prompt "prose" is a 425-token self-written English prose passage (not included; no other prompt was compared, so
how much the numbers depend on the text is not known); "prose-424" is the same passage cut to 424 tokens so the prefill/decode
boundary lands on a whole ubatch.

| Cell | Binary | Cache | -b/-ub | Prompt (tokens) | Generated | Prompt tok/s | Decode tok/s | Peak footprint | Swap before/after |
|---|---|---|---|---|---|---:|---:|---:|---|
| A reference | unpatched | 48 GiB | 2/2 | lighthouse (14) | 64 | 3.43 | 5.67 | 49.0 GiB | 0.2 / 0.2 GiB |
| B sustained | unpatched | 48 GiB | 2/2 | prose (425) | 256 | 5.90 | 5.38 | 49.0 GiB | 0.2 / 0.2 |
| B trace | 0001 | 48 GiB | 2/2 | prose (425) | 256 | 5.85 | 5.40 | 49.0 GiB | 0.2 / 0.2 |
| B2 trace | 0001 | 48 GiB | 2/2 | prose, no final newline (425) | 256 | 5.01 | 4.84 | 49.0 GiB | 0.2 / 0.2 |
| B3 trace | 0001 | 48 GiB | 2/2 | prose-424 (424) | 256 | 5.27 | 4.96 | 49.0 GiB | 0.2 / 0.2 |
| B ub28 | unpatched | 48 GiB | 28/28 | prose (425) | 32 | 6.62 | 4.76 | 49.0 GiB | 0.2 / 0.2 |
| B ub32 | unpatched | 48 GiB | 32/32 | prose (425) | refused at startup (capacity permits 29; 28 was the largest successful ubatch tested) | n/a | n/a | 29.5 GiB | 0.2 / 0.2 |
| D 64 GiB | unpatched | 64 GiB | 2/2 | prose (425) | 256 | 6.39 | 5.91 | 65.0 GiB | 0.2 / 0.2 |

"Generated" is the token count asked for; the engine's perf line counts one fewer eval run (the first token comes
out of the prompt pass). Decode tok/s = eval runs / eval time. The compressor stayed between 2.3 and 2.6 GiB in
every cell. No cell was stopped by the guard.

**B ub32** failed by design at context creation with: `MoE cache direct I/O: a ubatch of 32 tokens can select 256
experts of layer 38, more than the 237 slots of its cache, it would read the mapped experts (raise --moe-cache-mib
or lower -ub)`.

**Outputs.** B, B trace, B2 trace and D 64 GiB wrote byte-identical stdout:
for this prompt, the unpatched build (trace off), the patched build (trace on) and the 64 GiB cache gave the
same stdout, and B2's prompt without its final newline tokenized to
the same 425 tokens. **Variance:** B2 did exactly the same work as B trace (identical counters below and identical
output) and was 10 to 14% slower (prompt 5.85 to 5.01 tok/s, decode 5.40 to 4.84 tok/s), about 110 minutes
later. That is one observed difference between two runs of identical work; it does not establish a threshold, but
it shows single-cell differences of that size can occur without any change in the work. B3 (a different prompt) and B ub28 (a different batch shape, which changes float summation
order) wrote different text, as expected.

### Cache and read counters (lifetime of each process, prompt and decode together)

The fork counts cache lookups in two buckets that are never merged: ubatches of at most 8 tokens and larger ones.
A hit is one distinct (layer, expert) already resident for that ubatch.

| Cell | Small-batch hits / misses (hit rate) | Large-batch hits / misses (hit rate) | Direct reads | Bytes read |
|---|---|---|---:|---:|
| A reference | 17,975 / 7,222 (71.34%) | none | 21,381 | 115.85 GB |
| B sustained | 147,790 / 58,188 (71.75%) | none | 174,207 | 946.11 GB |
| B trace | 147,790 / 58,188 (71.75%) | none | 174,207 | 946.11 GB |
| B2 trace | 147,790 / 58,188 (71.75%) | none | 174,207 | 946.11 GB |
| B3 trace | 147,439 / 58,203 (71.70%) | none | 174,252 | 946.53 GB |
| B ub28 | 8,113 / 3,441 (70.22%) | 14,319 / 41,365 (25.71%) | 107,946 | 724.53 GB |
| D 64 GiB | 162,202 / 43,776 (78.75%) | none | 130,947 | 717.60 GB |

"Bytes read" is what the loader requested from the files, including page alignment. It is not a measurement of
physical SSD traffic: some of those requests may have been served from RAM, and how many was not measured.

**B3, the one cell with an exact prefill/decode split** (424 = 212 whole ubatches of 2):
decode read **1.344 GB per token**; prefill read 603.8 GB for 424 tokens (1.42 GB per prompt token).
Inter-token latency over 255 decode steps: median 197.1 ms, p90 249.5 ms, p99 305.0 ms, max 400.1 ms.
The eviction trace counted 58,203 fills, 54,866 evictions and 47,765 reloads of an expert evicted earlier
(every reload checked against its eviction by `harness/evidence.py`); 10,275 distinct experts were evicted at
least once.

## Server cells (`llama-server`, patch 0001)

`-c 40960 -b 28 -ub 28 --parallel 1`, 48 GiB cache, `--jinja --reasoning off --reasoning-budget 0 --no-webui -lv 4`,
direct I/O with 8 threads and the bytes trace. Cache settings were the fork's defaults (see
[run.md](run.md#3-the-one-slot-server)), including an 8192 MiB host-RAM prompt cache.

The system prefix was a **30,329-token private text prefix (30,339 with template tokens); not included**. Each
turn added one short user message. Greedy (`temperature 0`, seed 1), up to 300 tokens per reply.

| Request | Tokens reused (`cache_n`) | Tokens evaluated (`prompt_n`) | Time to first token | Prompt tok/s | Reply tokens | Decode tok/s | Wall | Bytes read | Peak footprint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Turn 1 (cold) | 0 | 30,361 | 5,582.6 s (93.0 min) | 5.44 | 300 | 5.04 | 5,641.8 s | 59.81 TB | 50.0 GiB |
| Turn 2 | 30,660 | 22 | 4.26 s | 5.43 | 300 | 4.71 | 67.5 s | 496.0 GB | 50.4 GiB |
| Turn 3 | 30,981 | 16 | 4.09 s | 4.18 | 276 (end of turn) | 4.64 | 63.1 s | 453.0 GB | 50.8 GiB |
| Control 1: chat history re-rendered + new turn, as tokens | 31,272 | 19 | 3.14 s | 6.05 | 300 | 5.15 | 61.2 s | 441.3 GB | |
| Control 2: exact token append of control 1 + new turn | 31,590 | 15 | 2.53 s | 5.92 | 300 | 5.32 | 58.7 s | 424.4 GB | |

Five requests in total: one cold chat request (turn 1), two later chat requests (turns 2 and 3) through
`/v1/chat/completions` (`harness/server_turns.py`), and two later token-array control requests through
`/completion` (`harness/server_token_turns.py`). Each of the four later requests reused the whole previous
conversation:
`cache_n` equals the previous prompt plus its reply minus the last sampled token, which is never fed back. The
server log for the whole session has no `restored context checkpoint` and no `forcing full prompt re-processing`
line. Peak footprint over the whole server process: **51.4 GiB**; swap 0.2 GiB throughout.

Turn 1's bytes include its 300-token reply. Separated with the trace, the prefill alone read **59.39 TB, 1.96 GB
per prompt token**, over about 1,085 ubatches of 28 tokens: on average 54.6 GB requested and 5.1 s per ubatch.
Server lifetime counters: small-batch hit rate 73.38% (368,471 / 133,697), large-batch 16.19% (723,557 /
3,746,345), 9,073,560 direct reads, 61.63 TB.

The server's caches at `-c 40960`: attention latent cache 440.00 MiB (11 layers, f16), indexer key cache
330.00 MiB (11 layers, f16), recurrent state 145.56 MiB (R 9.56 + S 136.00, f32, one cell), compute buffer
174.01 MiB. Context checkpoints of 145.563 MiB each were created near the end of each prompt (13 in the session).

## Eviction parity on a fixture

16 of 16 runs byte-identical. See [eviction-parity.md](eviction-parity.md).

## What the numbers say

- **It runs within a 48 GiB expert cache** plus 1 to 3.5 GiB for everything else (peak 49.0 GiB for the CLI,
  51.4 GiB for the server at 30k context), and swap never grew.
- **Decode is 4.6 to 5.9 tok/s.** Per-token time tracks the bytes read per token closely
  ([prefill.md](prefill.md#decode)). On the same prompt the 64 GiB cache raised the hit rate from 71.8% to 78.8%
  and cut bytes read by 24%; decode went from 5.38 to 5.91 tok/s, a 10% gain, the same size as the
  10 to 14% difference observed between the two identical runs above, so one pair of cells does not establish it.
- **Prefill is about as slow as decode,** so a long prompt is the expensive part: 93 minutes for 30k tokens.
- **A loaded prefix was cheap to keep using in the four requests that followed the cold one** (two later chat
  requests, two later token-array control requests; five requests in total): 2.5 to 4.3 s to the first token, 59 to
  68 s for up to 300 tokens. Longer conversations were not tested.
