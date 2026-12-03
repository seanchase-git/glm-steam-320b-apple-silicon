# Run it

Variables used below (no defaults; set them to your own paths):

```sh
export ENGINE_SRC=...   # the engine tree from build.md
export MODEL_DIR=...    # where the weights go: needs 201 GB free on a fast internal SSD
export OUT=...          # where runs, logs and results go
export SHARD1="$MODEL_DIR/TheDrummer_GLM-Steam-320B-A18B-v2-Q4_K_M/TheDrummer_GLM-Steam-320B-A18B-v2-Q4_K_M-00001-of-00006.gguf"
```

## 1. Stage the weights

The six Q4_K_M shards of `bartowski/TheDrummer_GLM-Steam-320B-A18B-v2-GGUF`, pinned to revision
`edf3dfdf9e97855a2875c5a5c56be7ceb4797c4c`: 200,828,233,248 bytes in all. With the Hugging Face CLI
(`pip install -U huggingface_hub`), resumable; re-run the same command after an interruption:

```sh
hf download bartowski/TheDrummer_GLM-Steam-320B-A18B-v2-GGUF \
  --revision edf3dfdf9e97855a2875c5a5c56be7ceb4797c4c \
  --include "TheDrummer_GLM-Steam-320B-A18B-v2-Q4_K_M/*.gguf" \
  --local-dir "$MODEL_DIR"
```

Then verify every size and SHA-256 against the pinned manifest (a filtered copy of the Hugging Face API answer
ships in `harness/data/`). Hashing 200 GB took about 70 s here:

```sh
python3 harness/verify_weights.py --weights "$MODEL_DIR" --out "$OUT/verification.json"
```

| File (in `TheDrummer_GLM-Steam-320B-A18B-v2-Q4_K_M/`) | Bytes | SHA-256 |
|---|---:|---|
| `...-Q4_K_M-00001-of-00006.gguf` | 38,863,994,336 | `b3ad0628f00957dd7deb5f651561f762ab55b813c588d31bd9d5a8cf5ce6cae0` |
| `...-Q4_K_M-00002-of-00006.gguf` | 38,865,904,256 | `3a6dde68430f96cc52ecc1f34e171dbba6261622deb234c277bbc4161c6ea561` |
| `...-Q4_K_M-00003-of-00006.gguf` | 39,742,424,480 | `8f4ac810e69e3c8572c6a9d9cbb7a074e8b4c1044cff64b387d3b9e5f9a63e32` |
| `...-Q4_K_M-00004-of-00006.gguf` | 39,497,771,712 | `aeff9b4788ccc751784723407f3215766bda80060461e8dec9d3695ff2bee755` |
| `...-Q4_K_M-00005-of-00006.gguf` | 39,727,203,328 | `67c16bb7c663a7630db64d028602ad7d423c7088a130943eb53c88ddc51ef428` |
| `...-Q4_K_M-00006-of-00006.gguf` | 4,130,935,136 | `b49a6bf6af5bfd77b0bf4a2225767c08e3a63aa3e7dcdce9f40c9324b4e551e6` |

Leave the six files together and pass only shard 00001 to the engine; it opens the rest itself. The splitter
assigns whole tensors to shards, so one layer's gate, up and down expert tensors can sit in different shards; the
fork's direct reads handle that (and the parity fixture tests it).

## 2. One guarded completion

Run every engine through `harness/runner.py`. It starts the engine held, attaches `tools/mem-guard.py` to the
engine's own pid, waits until the guard has armed, then releases the engine. The guard stops the engine if its
footprint passes `--guard-footprint-gib` (default 100) or "displaced" memory passes `--guard-displaced-gib`
(default 16): the machine's compressed memory plus the swap used beyond a floor (the swap in use when the guard
armed, lowered whenever swap use falls below it), for two samples in a row. Each run gets one directory with the command,
binary hashes, stdout, stderr, the guard log and a result summary.

```sh
python3 harness/runner.py --engine "$ENGINE_SRC/build/bin/llama-completion" --out-root "$OUT/runs" \
  --label first --guard-interval-s 2 \
  --env LLAMA_MOE_CACHE_DIRECT_IO=1 --env LLAMA_MOE_CACHE_DIRECT_IO_THREADS=8 -- \
  --verbosity 4 -m "$SHARD1" -no-cnv -ngl 99 --cpu-moe --moe-cache-mib 49152 -fit off -nr \
  -c 4096 -b 2 -ub 2 --no-warmup --temp 0 -s 1 -n 64 \
  -p "The old lighthouse keeper climbed the spiral stairs one last time, and"

python3 harness/evidence.py "$OUT/runs/<stamp>-first/engine.stderr" --direct-io
```

The measured run of these flags used the **unpatched** `llama-completion` (`$ENGINE_SRC/build/bin` of a tree without patch 0001); it took 20 s end to end (3.8 s from process start to the first evaluation). This command with the patched binary was not timed. `evidence.py` refuses a log
that did not reach normal teardown, and prints tokens, tok/s, both cache hit-rate buckets and the bytes read.

| Flag / variable | Why |
|---|---|
| `--cpu-moe` | Keep the routed-expert weights out of the GPU's model buffers (fork help: "keep all MoE weights in the CPU"). With `--moe-cache-mib` they are served from the expert cache instead. |
| `--moe-cache-mib 49152` | The GPU expert cache: 48 GiB here, split into pools by tensor layout. 65536 (64 GiB) also ran. |
| `LLAMA_MOE_CACHE_DIRECT_IO=1` | Read missing experts from the shard files with `F_NOCACHE` reads instead of through the memory map (`src/llama-moe-cache.cpp:37`, `:112`). |
| `LLAMA_MOE_CACHE_DIRECT_IO_THREADS=8` | Parallel read workers. |
| `-ngl 99` | Every layer's non-expert weights on the GPU. |
| `-fit off` | Do not let the engine adjust unset parameters to fit memory; the expert cache size is explicit. |
| `-nr` | No weight repacking. |
| `-b 2 -ub 2` | Small batches. The fork's direct-I/O cache refuses ubatches above 32 tokens, and at 48 GiB the smallest pool (Q5_K, 237 slots) has capacity for at most 29 (see [prefill.md](prefill.md)). |
| `--no-warmup` | Skip the warmup pass, which would read experts for nothing. |
| `--verbosity 4` | Prints the cache and direct-I/O totals at teardown that `evidence.py` needs. |
| `LLAMA_MOE_CACHE_DIRECT_IO_TRACE=1` | Optional: one cumulative bytes-read line per ubatch, so `evidence.py` can split prefill from decode. |

## 3. The one-slot server

The server measurements in [results.md](results.md) used the patch-0001 `llama-server` at `-c 40960` with the
engine flags on the first three lines after `--` below, plus `-lv 4 --no-webui`. They did not pass the cache
flags on the fourth line; the fork's defaults applied, which are the same values (`common/common.h:578, 636-641`) except
`--cache-ram`: the measured server had its default 8192 MiB host-RAM prompt cache enabled. For interactive use the
server was later run with the fourth line as written and `-c 65536`; that run was **not measured**. Use
`-c 40960` to stay inside the measured range.

```sh
python3 harness/runner.py --engine "$ENGINE_SRC/build-server/bin/llama-server" --out-root "$OUT/runs" \
  --label server --server --guard-interval-s 2 \
  --env LLAMA_MOE_CACHE_DIRECT_IO=1 --env LLAMA_MOE_CACHE_DIRECT_IO_THREADS=8 -- \
  -m "$SHARD1" --host 127.0.0.1 --port 8080 --parallel 1 \
  -ngl 99 --cpu-moe --moe-cache-mib 49152 -fit off -nr -c 40960 -b 28 -ub 28 --no-warmup \
  --jinja --reasoning off --reasoning-budget 0 \
  --cache-prompt --cache-reuse 0 --no-context-shift --cache-ram 0 --ctx-checkpoints 32 \
  --path "$OUT/webui"        # or --no-webui; see build.md for the UI files
```

Stop it with Ctrl-C (or SIGTERM to the runner); the runner stops the server and the guard and records the end as
`stopped_on_request`. Add `-lv 4` and `--env LLAMA_MOE_CACHE_DIRECT_IO_TRACE=1` if you want per-turn bytes from
`harness/server_turns.py`.

| Flag | Why |
|---|---|
| `--host 127.0.0.1` | Loopback only. The server has no API key by default. |
| `--parallel 1` | One slot. The long prefix lives in that slot's state; a second slot would split `-c` and could take a request to a slot without the prefix. |
| `-c 40960` | Context per slot, in tokens. The attention and index caches were 440 MiB + 330 MiB at 40,960; the recurrent state is a fixed 145.6 MiB. |
| `-b 28 -ub 28` | Prompts are read 28 tokens per step. 28 was the largest successful ubatch tested. Capacity permits 29. The run at 32 was refused. On a 425-token prompt, 28 was 1.12x faster than 2. |
| `--jinja` | Render chats with the chat template embedded in the GGUF (see below to print it). |
| `--reasoning off --reasoning-budget 0` | No thinking block. A thinking block that the client does not send back changes the re-rendered history and costs the prefix reuse ([prefix-reuse.md](prefix-reuse.md)). |
| `--cache-prompt` | Reuse the slot's cached tokens for the common prefix of the next request. |
| `--cache-reuse 0` | No chunk shifting. The server does not turn it off for this model by itself ([prefix-reuse.md](prefix-reuse.md)). |
| `--no-context-shift` | Never shift the context when it fills; stop instead. |
| `--cache-ram 0` | No host-RAM prompt cache. Kept off so the slot's own state is the only cache in play. |
| `--ctx-checkpoints 32` | Recurrent-state checkpoints the server may restore to (145.6 MiB each). |
| `--path <dir>` | Serve a static web UI from this directory. |

**A chat UI.** Open `http://127.0.0.1:8080/` if you served UI files with `--path`, or point any OpenAI-compatible
client at `http://127.0.0.1:8080/v1`. Keep the system prompt byte-identical from turn to turn, and if the client
receives `reasoning_content`, send it back unchanged in the assistant history. Expect the first message to take as
long as its prompt takes to read: about 93 minutes for 30,000 tokens.

**The chat template.** This repository does not include the model's template. `--jinja` uses the one embedded
in the GGUF metadata (`tokenizer.chat_template`). To read it, ask a running server (`/props` returns it as
`chat_template`, `tools/server/server-context.cpp:5259` at the pinned commit):

```sh
curl -s http://127.0.0.1:8080/props | python3 -c 'import json,sys; print(json.load(sys.stdin)["chat_template"])'
```

or print it from your own shard without starting anything. This needs the engine tree's `gguf-py` installed with
its dependencies (numpy and PyYAML among them): `pip install -r requirements-gguf.txt` with `ENGINE_SRC` set, which
is `pip install "$ENGINE_SRC/gguf-py"`.

```sh
python3 -c '
import sys
from gguf import GGUFReader
f = GGUFReader(sys.argv[1]).fields["tokenizer.chat_template"]
sys.stdout.write(bytes(f.parts[f.data[0]]).decode("utf-8"))
' "$SHARD1"
```

The server's startup log (`--verbosity 4` or `-lv 4`) shows only the first characters of it.

**Timing turns.** `harness/server_turns.py` sends a system prefix and several user turns and records, per turn,
time to first token, the server's own `timings` (`cache_n` reused, `prompt_n` evaluated), bytes read and peak
memory. It writes the text only to a `private/` subdirectory and hashes and numbers to `turns.json`.

```sh
python3 harness/server_turns.py --url http://127.0.0.1:8080 --prefix-file my-prefix.txt \
  --user "First message." --user "Second message." --user "Third message." \
  --server-log "$OUT/runs/<stamp>-server/engine.stderr" --guard-log "$OUT/runs/<stamp>-server/guard.log" \
  --out "$OUT/turns"
```

`harness/server_token_turns.py` is the control used here: two more turns sent as explicit token arrays through
the native `/completion` endpoint, so the second request is an exact token append of the first.
