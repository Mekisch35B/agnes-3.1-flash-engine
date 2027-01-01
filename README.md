# Agnes-3.1-Flash Bare-Metal Inference Engine

An ultra efficient bare-metal, zero-bloat C++20 + CUDA inference engine tailored specifically for **`Agnes-AI/Agnes-3.1-Flash`**. It runs the full precision model, not a pre-quantized build: it starts from the original checkpoint and quantizes it internally. It serves OpenAI, Anthropic, Responses, and Strata-parity APIs plus an embedded single-file WebUI on `http://127.0.0.1:8080`.

## Requirements

- Linux (x86-64) with an NVIDIA GPU and a working CUDA driver.
- CUDA Toolkit 11.8 or newer (tested with CMake, GCC 13, and an RTX 4070 Super / SM 89).
- CMake 3.18 or newer, a C++20 compiler, and `nvidia-smi`.
- The `Agnes-3.1-Flash` model files (safetensors plus `tiktoken.model`), unpacked into one folder.
- Optional: `python3` with Pillow, only for image input.

The engine is tuned for the RTX 4070 Super (SM 89). It also builds for other CUDA GPUs (see [Portable build](#portable-build)). Expect different speed and memory behavior on other cards.

## Model files

Download the model from Hugging Face: `Agnes-AI/Agnes-3.1-Flash`. Put all of its files in one folder. By default the scripts look in `models/Agnes3.1` inside this repo. The folder `models/` is ignored by git.

The engine needs about the same disk space as the original model for the packed files. It does not copy the model weights, so keep the original folder.

## Build, Pack & Run

```bash
# 1. Build packer, engine, server, and unit tests
./build.sh

# 2. Pack models/Agnes3.1 -> models/Agnes3.1-pack
./pack.sh

# 3. Run unit tests (the tokenizer test runs only if AGNES_MODEL_DIR is set)
./build/agnes-tests

# 4. Start server + WebUI on http://127.0.0.1:8080
./start.sh
```

If your model is in a different place, set the paths:

```bash
MODEL_DIR=/data/models/Agnes3.1 PACK_DIR=/data/models/Agnes3.1-pack ./pack.sh
MODEL_DIR=/data/models/Agnes3.1 PACK_DIR=/data/models/Agnes3.1-pack ./start.sh
```

You can also run the binaries directly:

```bash
./build/agnes-server --model-dir /path/to/model --pack-dir /path/to/pack
```

### Configuration

All settings are optional. Use a command-line flag or an environment variable.

| Setting | Flag | Environment variable | Default |
| --- | --- | --- | --- |
| Model folder | `--model-dir` | `AGNES_MODEL_DIR` | `/mnt/Daten/Agnes3.1` (scripts only) |
| Pack folder | `--pack-dir` | `AGNES_PACK_DIR` | `/mnt/Daten/Agnes3.1-pack` (scripts only) |
| Listen address | `--host` | `HOST` (scripts) | `127.0.0.1` |
| Port | `--port` | `PORT` (scripts) | `8080` |
| Max context | `--max-ctx` | — | `8192` |
| N-gram cache (MB) | `--ngram-cache-mb` | `NGRAM_CACHE_MB` (scripts) | `512` |
| Expert profile | `--profile` | `PROFILE` (scripts) | `profiles/expert_profile.json` |
| Disable MTP | `--no-mtp` | — | MTP on |
| Disable CPU fallback | `--no-cpu-fallback` | — | CPU fallback on |
| Prompt cache slots | `--prompt-cache-slots` | `AGNES_PROMPT_CACHE_SLOTS` | `3` |
| API key (optional) | `--api-key` | `AGNES_API_KEY` | off |
| Max waiting requests | `--max-queue` | `AGNES_MAX_QUEUE` | `8` |
| Image detail cap (pixels) | — | `AGNES_VISION_MAX_PIXELS` | `147456` |
| Host-RAM expert slots | `--expert-ram-slots` | `AGNES_EXPERT_RAM_SLOTS` | auto |
| Prompt cache file | `--prompt-cache-file` | `AGNES_PROMPT_CACHE_FILE` | off |
| Prefill batch chunk | `--prefill-chunk` | `AGNES_PREFILL_CHUNK` | `8` |

Run `./build/agnes-server --help` for the full flag list.

### Image detail and speed

The image encoder resizes each image to at least 65,536 pixels and at most
`AGNES_VISION_MAX_PIXELS` pixels (default 147,456, about 384x384). A higher cap keeps
more detail (small text, fine objects) but costs more CPU time. Encoding time grows
about linearly with pixel count: about 3 s at 147,456, 7.5 s at 262,144 (512x512) and
28 s at 589,824 (768x768) on a 20-thread CPU. The model file allows much larger
images; raise the cap only if you need the detail.

Expert blocks that do not fit in host RAM are read from disk with a parallel
read-ahead reader (8 threads, aligned buffers, direct I/O when the file layout
allows it) and uploaded to the GPU as each read lands. Limit the host-RAM expert
slots with `--expert-ram-slots` / `AGNES_EXPERT_RAM_SLOTS` to reserve memory.

Encoded images are cached in memory (16 entries). The same image in a chat history
is free after the first turn, also when it arrives in a different base64 wrapper with
the same pixels. The vision weights (about 490 MB) stay in RAM after the first image.
Use `POST /api/control/vision` with `{"unload":true}` to free them, or
`{"clear_cache":true}` to drop cached embeddings.

### Prompt cache on disk

Set `--prompt-cache-file PATH` (or `AGNES_PROMPT_CACHE_FILE`) to save the recent prompt
states to a file when the server stops and load them again on the next start. This keeps
the prompt cache across restarts, so a new session does not prefill a known chat again.
The file is about 300 MB for each cached prompt (up to the prompt-cache slot count).

### Batched prompt prefill

Text-only prompts are prefilled in chunks of up to 8 tokens. Each chunk batches the dense
projections, the shared expert and the routed experts (one weight read per unique expert),
while DeltaNet/QSA state updates stay in token order. Set `--prefill-chunk N`
(`AGNES_PREFILL_CHUNK`, range 1..8) to change the chunk size. `N=1` or
`AGNES_BATCH_PREFILL=0` turns batching off for A/B tests. Image prompts and MTP still use
the token-by-token path.

### Reply limits and thinking budget

The WebUI defaults to 8192 max tokens (the full remaining 8192-token context) and shows a
warning if a reply stops at the token limit. The default thinking budget depends on
reasoning effort (`low` 512, `medium` 1024, `high` 2048, `xhigh` 4096 tokens). Requests
can override it with `reasoning_budget` or `max_thinking_tokens` (`-1` = no cap). The
engine always leaves room for the answer. A small fixed cap (the old 256 tokens) cut
xhigh thinking mid-sentence and produced weak or incomplete code.

### JSON mode

Set `response_format` to `{"type":"json_object"}` (or send `"json_mode": true`). The
sampler masks the vocabulary so the reply is one valid JSON value, for example
`{ "name": "Alice", "age": 30 }`. In JSON mode the server turns thinking off so the
JSON starts at once. Schemas are not enforced by the mask; only JSON syntax is.

### Expert I/O and CPU fallback overlap

Experts are read from SSD with a small parallel `pread` pool (8 threads, aligned buffers).
On SSD-backed setups, files are read for the whole layer before the experts run, and CPU
fallback experts compute on host threads while the GPU runs the queued experts. Both the
single-token and batched prefill paths use this overlap. The KV cache stays in FP16.

### API key and request limit

If `AGNES_API_KEY` (or `--api-key`) is set, all endpoints except `/`, `/index.html`
and the health checks need the key. Send it as `Authorization: Bearer KEY`, as
`x-api-key: KEY`, or as `?api_key=KEY`. For the WebUI, open
`http://127.0.0.1:8080/?api_key=KEY`.

The engine runs one generation at a time. Up to `AGNES_MAX_QUEUE` requests (default 8)
may wait or run; more get `503 server busy`. A streaming client that disconnects stops
its generation early so the next request does not wait for it.

### Run as a service

`deploy/agnes-server.service` is an example systemd unit. Edit the paths and user,
then copy it to `/etc/systemd/system/`, run `systemctl daemon-reload` and
`systemctl enable --now agnes-server`.

### Portable build

By default, CMake builds for the GPU and CPU in the current machine (CMake 3.24+ uses `native`). To build a binary that runs on other GPUs, set the CUDA architectures yourself. For example, for RTX 3000 and RTX 4000 cards:

```bash
./build.sh   # first run to create the build folder
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="86;89" -DAGNES_NATIVE=OFF
cmake --build build -j"$(nproc)"
```

`AGNES_NATIVE=OFF` removes `-march=native`, so the CPU code is also portable. See the [CUDA GPU list](https://developer.nvidia.com/cuda-gpus) for your compute capability. A binary that includes a PTX fallback (for example `89-virtual`) also runs on newer GPUs, with a slower first start.

### Troubleshooting

- `ERROR: port 8080 ... already in use`: another `agnes-server` is still running. Stop it or set `PORT=8081`.
- `invalid or old-format ngram.bin header`: the pack was made by an older engine version. Run `./pack.sh` again to rebuild `ngram.bin`.
- `failed to open .../dense.bin` or `.../experts.bin`: the pack folder is incomplete. Run `./pack.sh` again.
- `model directory is not set`: pass `--model-dir` / `--pack-dir`, or set `MODEL_DIR` / `PACK_DIR` for the scripts.
- `CUDA architecture ... is not supported`: this engine needs SM 61 or newer. See [Portable build](#portable-build).

### What was verified

`AUDIT.md` lists the bugs that were found and fixed. It also records the manual quality checks, such as `17*23` -> `391` and correct tool-call output. Those checks were done on the author's machine with the model files above. They are not part of an automated test suite. Speed and quality numbers depend on your GPU, disk, and model build.

## Key Architecture Optimizations
- **Layer 16–27 Weight Deduplication:** Verified 192/192 tensor pairs across layers 16–27 are byte-for-byte identical; stores **40 unique decoder layers** instead of 48 (saving ~3.4 GiB of MoE experts and granting **3× VRAM cache leverage** for shared slots 16–19) while keeping **48 distinct KV/recurrent states**.
- **Quality-First Mixed Precision (`AGNESPAK-v1`):**
  - Sensitive weights (norms, routers, gates, hyper-connection injection, conv1d, A_log, dt_bias): **FP32**
  - Always-on dense matrices (DeltaNet, Sparse QSA, Shared Experts, HC mix, PLE projections, `lm_head`, `embed_tokens`, ViT): **Q8_0** (8.5 bpw)
  - MoE experts (40 unique + 1 MTP layer × 256 experts): **Q4_G32** (4.5 bpw, MSE-calibrated 5-point scale search per 32-weight block)
  - 20.48B-param n-gram table (layer 2 PLE, 128 shards): **Q4_NG** (66 bytes/row → ~9.84 GiB on SSD with bounded RAM LRU cache). This was later changed to Q8_NG (130 bytes/row); see `AUDIT.md` item 19.
- **3:1 Hybrid Attention & 2,048-Token QSA Indexer:** Constant-size FP32 DeltaNet recurrent state (~72 MB total across 36 layers) + FP16 KV cache with compressed 4:1 mean-pooled ReLU indexer budget.
- **4-Stream Hyper-Connections & PLE:** Exact grouped RMSNorm `(1 + w)`, low-rank SiLU/sigmoid stream mixing, signed-sqrt PLE gating, and dilated causal conv1d.
- **Live Expert Frequency Telemetry & Self-Tuning Residency Controller:**
  - Tracks activation counts, EWMA frequency, recency, layer-to-layer co-activation, and PCIe H2D stall time per expert.
  - Dynamically pins/evicts experts within hard VRAM watermarks protecting KV cache & compute buffers.
  - Predictively prefetches likely next-layer experts onto a dedicated non-blocking CUDA copy stream (`copy_stream`).
  - Adaptive MTP speculative decoding gating scales draft length based on rolling token acceptance rate.
  - Persists learned expert frequency profiles under `./profiles/expert_profile.json` for instant warm start.
- **On-Demand 27-Layer Vision Encoder:** Loaded only when images arrive so pure text decode keeps full VRAM budget for MoE experts. It runs on the CPU with AVX2/FMA, caches encoded images, and stays in RAM after the first image (unload with `/api/control/vision`).

## Endpoints (`127.0.0.1:8080`)
- **WebUI:** `GET /`
- **OpenAI:** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`
- **Anthropic:** `POST /v1/messages`
- **Responses:** `POST /v1/responses`
- **Strata-parity ops:** `GET /health`, `/healthz`, `/ready`, `/readyz`, `/api/info`, `/v1/status`, `/metrics`, `/api/telemetry`, `/api/telemetry/stream`
- **Controls:** `POST /api/control/mtp`, `POST /api/control/vision`, `GET /api/profile`, `POST /api/profile/save`, `POST /api/profile/reset`

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE). You may use, change, and share it, including for commercial use, if you keep the license and copyright notices and state your changes.
