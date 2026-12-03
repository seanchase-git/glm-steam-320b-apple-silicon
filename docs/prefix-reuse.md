# Prefix reuse: how the second turn reached its first token in 4.26 s instead of 93 minutes

(It took 67.5 s to finish its 300-token reply; the cold first turn took 93 minutes to its first token.)

Labels used in this file:
**[measured]** observed in the runs in [results.md](results.md);
**[source]** read in the fork's source at commit `a70ed5c5` (paths are relative to the engine tree; line numbers
were checked against that commit);
**[inferred]** reasoning from the two above, not tested;
**[untested]** a mechanism that exists but was not exercised on this model.

## What has to survive between turns

GLM-Steam is a GLM5-Next model: 45 decoder layers, of which 34 use KDA linear attention (a recurrent state) and
11 use sparse attention with a learned index. Between two turns the server keeps three things for the slot:

| State | Size here | Grows with context? |
|---|---|---|
| Attention latent cache: 11 layers, 512 f16 values per token | 440.00 MiB at 40,960 cells = 11,264 B per token **[measured]** | yes |
| Index key cache: 11 layers, 384 f16 values per token | 330.00 MiB at 40,960 cells = 8,448 B per token **[measured]** | yes |
| KDA recurrent state: one cell holding the state after the last token | 145.56 MiB (R 9.56 + S 136.00 MiB, f32) **[measured]** | no |

The recurrent state is the difference from an ordinary transformer. It exists **only for the last position**. An
attention cache can be cut back to any earlier token; the recurrent state cannot be rewound. To continue from an
earlier position the server needs a saved copy of the recurrent state at or before that position: a *context
checkpoint* (145.563 MiB each here) **[measured]**.

## How the second turn reused the prefix

1. The server compares the new prompt's tokens with the tokens already in the slot and keeps the common prefix:
   `n_past = slot.prompt.tokens.get_common_prefix(input_tokens)` (`tools/server/server-context.cpp:3700`)
   **[source]**.
2. For this hybrid memory, the slot's earliest usable position is the larger of the two caches' minimum positions
   (`src/llama-memory-hybrid.cpp:172-175`), so it is the recurrent state's position: the last token in the slot
   **[source]**.
3. If the new prompt contains *all* cached tokens and adds more, the first token to evaluate is exactly the one after
   the recurrent state, the threshold test passes (`server-context.cpp:3788-3795`), no checkpoint is needed, and
   only the new tokens are evaluated **[source]**.
4. Otherwise the server searches the checkpoints for one at or before the divergence (`server-context.cpp:3847-3885`).
   If none qualifies it logs `forcing full prompt re-processing due to lack of cache data` and starts from token 0
   (`server-context.cpp:3887-3892`) **[source]**.

On this model, turns 2 and 3 hit case 3: `cache_n` 30,660 and 30,981 (the whole previous conversation), `prompt_n`
22 and 16, 4.26 s and 4.09 s to the first token, and no checkpoint restore or full-reprocess line anywhere in the
server log **[measured]**.

## Conditions for an incremental turn

All of these held in the measured turns **[measured]**; the reason each one matters is **[source]** as above.

1. **The new prompt starts with every token the slot holds.** For a chat API this means the server must re-render
   the same history to the same tokens:
   - the system prefix byte-identical every turn (nothing per-turn, such as a date, before or inside it);
   - each earlier assistant message sent back exactly as generated. If the model produced a thinking block and the
     client drops `reasoning_content`, the template renders a different history. `server_turns.py` sends it back;
     the measured server ran with `--reasoning off --reasoning-budget 0`, and the replies had no reasoning text;
   - the same template and the same template variables every turn.
2. **The new prompt is longer than the cached tokens.** A request whose prompt is exactly the cached tokens (for
   example re-sending the same request) makes the server step back one token to get logits
   (`server-context.cpp:3910-3914`), which needs a checkpoint at N-1 **[source]**.
3. **One slot, the same slot.** `--parallel 1`, `cache_prompt` on (the default). A request routed to another slot
   starts cold **[inferred]**.

## Three ways it can silently re-read the prefix

None of these is an error, and none was triggered in the measurements. The request succeeds; it just re-reads
from the last usable checkpoint, or from token 0 if there is none, which for a 30k prefix costs up to the full cold
time (93 minutes here) **[inferred from the source paths above, not tested]**:

1. **Anything changes inside the prefix.** One edited character in the system text, a different rendering of an
   earlier assistant turn (dropped reasoning, different whitespace), a new template. The common prefix ends at the
   change; in the measurement the server created context checkpoints only near the end of each prompt **[measured]**, so a
   change early in the prefix would find none and the server would reprocess from 0.
2. **The identical prompt is sent again** (case 2 above). With checkpoints at the end of the last prompt it may
   recover from one; without them it reprocesses.
3. **The slot loses its state.** A server restart, a different slot, or a client that sends a truncated history.
   The state lives only in memory unless it is saved (below).

**Flags to keep off** **[source]**: the server turns off `--cache-reuse` and context shift only when the memory
reports it cannot shift (`server-context.cpp:1327-1337`). This hybrid memory answers with its attention cache's
capability (`src/llama-memory-hybrid.cpp:133-136`), so the server leaves both enabled if asked. Chunk reuse shifts
cached attention entries to new positions; context shift discards old tokens and shifts the rest. Neither can
update a recurrent state that already absorbed the discarded or moved tokens **[inferred]**. Run with
`--cache-reuse 0 --no-context-shift` (both are the fork's defaults). Neither was tested enabled **[untested]**.

## What to check in the evidence

- In each response's `timings` (the last streamed chunk): `cache_n` should equal the previous prompt plus its reply
  minus one (the last sampled token is never fed back, `server-context.cpp:582`), and `prompt_n` should be just the
  new tokens. `harness/server_turns.py` records both.
- In the server log (run with `-lv 4`): `restored context checkpoint` means the turn rolled back to a checkpoint and
  re-read from there; `forcing full prompt re-processing` means it started over.

## Saving and restoring the slot **[untested on this model]**

The fork's server can write a slot to disk and read it back (`--slot-save-path <dir>`, then
`POST /slots/0?action=save` / `?action=restore` with `{"filename": "<bare name>"}`). Done at the end of the fixed
prefix, this would turn the 93-minute cold load into a file read after a restart. **This was not run on the
320B model.** `harness/slot_cache.py` implements the procedure and its checks, and is tested only against a fake
server; `harness/window.py` drives the whole experiment.

**What the file holds** **[source]**:

- magic `ggsq` and version 4 (`include/llama.h:43, 48-49`), the token count and the token ids
  (`src/llama-context.cpp:3593-3611`);
- the sequence state: attention latent cache, then the recurrent state (`src/llama-memory-hybrid.cpp:190-193`),
  then the index key cache, written last (`src/llama-memory-hybrid-idx.cpp:256-263`);
- appended by the server: the slot's context checkpoints (`tools/server/server-context.cpp:2646`, called at
  `:3030`) and any draft-model state (none here).

**Estimated size** at the 30,339-token boundary of the measured prefix **[inferred]** from the per-token sizes
above:

| Part | Size |
|---|---:|
| Attention + index caches: 30,339 × (11,264 + 8,448) B | 570.3 MiB |
| Recurrent state | 145.6 MiB |
| Token ids and cell metadata | under 1 MiB |
| Each saved checkpoint | 145.6 MiB |
| **Total** | **about 716 MiB + 146 MiB per checkpoint** |

The file does not depend on `-c` or on the expert-cache size: only used cells are written, and expert weights are
not part of the sequence state **[source]**.

**What invalidates it:**

- **Loudly** **[source]**: a different magic or version (`src/llama-context.cpp:3548`); a different stream count,
  i.e. a different `--parallel` / KV layout (`src/llama-kv-cache.cpp:2178`); any layer count, type or row-size
  mismatch (`src/llama-kv-cache.cpp:2567-2689`, `src/llama-memory-recurrent.cpp:1122-1236`); more tokens than the
  slot context (`tools/server/server-context.cpp:3090`); token ids the vocabulary rejects (`:3094`). The server then
  answers `Unable to restore slot` and clears the slot (`:3100-3102`).
- **Softly** **[source]**: a damaged checkpoint appendix is ignored with a warning (`server-context.cpp:2697-2715`);
  the restore still works, but a later non-append request has nothing to roll back to.
- **Silently** **[source]**: the sequence file names no model. Another model whose cache shapes happen to match
  would load it without an error and produce nonsense. `slot_cache.py` writes a manifest beside each file: token
  count, file SHA-256, the SHA-256 of the `--server-bin` it is given (hashed at save time; the save is refused if
  the binary cannot be hashed), and any `--meta KEY=VALUE` you supply. On restore it checks the file hash, hashes
  the `--server-bin` again and requires it to match, checks the restored token count, and checks only the other
  fields you pass with `--expect KEY=VALUE` (empty values are refused). It does not check the model unless you
  pass it: `window.py` passes the model **path**, which does not detect a changed file at the same path.
- **By content** **[inferred]**: any change to the model weights, the prefix text or the template makes the saved
  state wrong for the new prompt even when it loads. Key the file by all three.

**What `slot_cache.py check` requires before it calls a restore exact**: the turn after restore sent the same
prompt token sequence as the same turn on the live slot (compared by SHA-256 of the id sequence, not just by count:
two prompts of equal length are different prompts), its anchor is the token sequence the slot file was saved from
(`prime-save` records the digest of the saved ids in the manifest, `restore` returns it, and `check` requires it
together with the restored token count), it generated the same token ids, `cache_n` equals the saved token count,
`prompt_n` equals only the new tokens, and the server log shows no checkpoint restore and no full reprocess during
the request. These digests are of token ids from your own prefix; they are written only to your local manifest
and result files, never to this repository.
