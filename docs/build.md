# Build the engine

The engine is Alex Schiltmans's fork of llama.cpp,
[llama.cpp-per-layer-experts](https://github.com/alexschiltmans/llama.cpp-per-layer-experts), pinned at commit
`a70ed5c5f4161c721dec2ea57d02d937d1d849f2`. This repository does not include the engine source; it ships two
patch files and the commands below.

Built here with Apple clang 21.0.0 (Xcode command line tools) and CMake 4.4.4 on macOS 26.7.3, M5 Max.

## 1. Fetch the pinned commit

A shallow fetch of the one commit is enough (about the size of a llama.cpp checkout):

```sh
export ENGINE_SRC="$PWD/engine-src"          # any empty directory you like
git init -q "$ENGINE_SRC" && cd "$ENGINE_SRC"
git remote add origin https://github.com/alexschiltmans/llama.cpp-per-layer-experts
git fetch --depth 1 origin a70ed5c5f4161c721dec2ea57d02d937d1d849f2
git checkout -q FETCH_HEAD
git log -1 --format=%H                        # a70ed5c5f4161c721dec2ea57d02d937d1d849f2
```

## 2. Apply patch 0001

```sh
export REPO=...   # your clone of this repository
git -C "$ENGINE_SRC" apply --check "$REPO/patches/0001-eviction-trace-and-fixture-shape.diff"
git -C "$ENGINE_SRC" apply         "$REPO/patches/0001-eviction-trace-and-fixture-shape.diff"
```

Patch 0001 adds an opt-in eviction trace (`LLAMA_MOE_CACHE_EVICT_TRACE=1`) and test-model size overrides used
only to build the parity fixture. With the trace off it still allocates the trace's bookkeeping and records which
expert each fill evicted. What was compared: on the real model, the unpatched build (trace off) and the patched
build (trace on) wrote byte-identical output for the same 425-token prompt (cells B and B trace, also B2 trace);
on the fixture, the patched build's streamed runs (trace on) and the unpatched build's stream-9 runs matched the
resident output for all four prompt/layout pairs ([eviction-parity.md](eviction-parity.md)). The patched build
with the trace **off** was never compared with the unpatched build, and the server cells ran only the patched
server. You can skip the patch if you only want to run the model; you need it for the parity proof.

Patch `experimental/0002-span-cap-read-split-timing.diff` applies on top of 0001. **It has never been built or
run**; it was only syntax-checked. Apply it only to experiment, in a separate tree, and treat any number it
produces as new evidence, not as a reproduction of this repository's results.

Both patches were checked to apply cleanly to the pinned commit with `git apply --check` (0002 after 0001).

## 3. Build the CLI tools

```sh
cmake -S "$ENGINE_SRC" -B "$ENGINE_SRC/build" \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF
cmake --build "$ENGINE_SRC/build" -j 8 --target \
  llama-completion llama-tokenize test-llama-archs llama-gguf-split llama-quantize test-moe-cache-io
```

Expected in `$ENGINE_SRC/build/bin/`: `llama-completion`, `llama-tokenize`, `llama-quantize`, `llama-gguf-split`,
`test-llama-archs`, `test-moe-cache-io`, and the shared libraries they load from that same directory
(`libllama.0.7.0.dylib`, `libllama-common.0.7.0.dylib`, `libggml*.0.27.0.dylib`, ...). **Keep the directory
together**: the executables link the libraries beside them, and `harness/runner.py` records the SHA-256 of the
executable and of every `.dylib` in its directory for each run.

`build/bin/test-moe-cache-io` is the fork's own test of the direct-read helpers; it printed
`test-moe-cache-io: OK` on this machine. `test-llama-archs`, `llama-quantize` and `llama-gguf-split` are only
needed to build the parity fixture.

For the parity matrix you also need an **unpatched** `llama-completion`: repeat step 3 in a second checkout of
the pinned commit without patch 0001.

## 4. Build the server

```sh
cmake -S "$ENGINE_SRC" -B "$ENGINE_SRC/build-server" \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$ENGINE_SRC/build-server" -j 8 --target llama-server
```

Expected: `$ENGINE_SRC/build-server/bin/llama-server` and its libraries in the same directory.

**The web UI.** At this commit the server build by default uses a prebuilt web UI fetched at build time
(`LLAMA_USE_PREBUILT_UI` defaults to ON, `CMakeLists.txt:137-138`). That download failed
here, so the server was built with `-DLLAMA_USE_PREBUILT_UI=OFF` (and `-DLLAMA_BUILD_UI=OFF`), which gives a server
without an embedded UI. For a browser chat, the static UI files of a stock llama.cpp server of the same version
were copied to a directory and served with `llama-server --path <that directory>`; that worked. The API endpoints
(`/v1/chat/completions`, `/completion`, `/slots`) do not need the UI at all.

## Binary hashes on this machine

Your hashes will differ (compiler, SDK and paths change the bytes). They identify which build produced which
result in [results.md](results.md).

| Binary | SHA-256 |
|---|---|
| `llama-completion`, unpatched (pinned commit) | `073703a05e467dd42cb2c89aa4e16aa07b94ea341b8587b23e287d07c5a111ef` |
| `llama-completion`, patch 0001 | `83982e6cdb11a8cdb4818a2c0c1df19f1853daa672204c5277d878fb4a364ae1` |
| `llama-server`, patch 0001 | `5a8e19fb88f0aff563bc4ebfb1f44f114e8f4b366da6c0ae1594051bd9f7d08b` |
