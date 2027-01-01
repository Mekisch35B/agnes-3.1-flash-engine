# Agnes-3.1-Flash Bare-Metal Inference Engine

An ultra efficient bare-metal, zero-bloat C++20 + CUDA (SM89 / RTX 4070 Super) inference engine tailored specifically for **`Agnes-AI/Agnes-3.1-Flash`**, serving OpenAI, Anthropic, Responses, and Strata-parity APIs plus an embedded single-file WebUI on `http://127.0.0.1:8080`.

## Key Architecture Optimizations
- **Layer 16–27 Weight Deduplication:** Verified 192/192 tensor pairs across layers 16–27 are byte-for-byte identical; stores **40 unique decoder layers** instead of 48 (saving ~3.4 GiB of MoE experts and granting **3× VRAM cache leverage** for shared slots 16–19) while keeping **48 distinct KV/recurrent states**.
- **Quality-First Mixed Precision (`AGNESPAK-v1`):**
  - Sensitive weights (norms, routers, gates, hyper-connection injection, conv1d, A_log, dt_bias): **FP32**
  - Always-on dense matrices (DeltaNet, Sparse QSA, Shared Experts, HC mix, PLE projections, `lm_head`, `embed_tokens`, ViT): **Q8_0** (8.5 bpw)
  - MoE experts (40 unique + 1 MTP layer × 256 experts): **Q4_G32** (4.5 bpw, MSE-calibrated 5-point scale search per 32-weight block)
  - 20.48B-param n-gram table (layer 2 PLE, 128 shards): **Q4_NG** (66 bytes/row → ~9.84 GiB on SSD with bounded RAM LRU cache)
- **3:1 Hybrid Attention & 2,048-Token QSA Indexer:** Constant-size FP32 DeltaNet recurrent state (~72 MB total across 36 layers) + FP16 KV cache with compressed 4:1 mean-pooled ReLU indexer budget.
- **4-Stream Hyper-Connections & PLE:** Exact grouped RMSNorm `(1 + w)`, low-rank SiLU/sigmoid stream mixing, signed-sqrt PLE gating, and dilated causal conv1d.
- **Live Expert Frequency Telemetry & Self-Tuning Residency Controller:**
  - Tracks activation counts, EWMA frequency, recency, layer-to-layer co-activation, and PCIe H2D stall time per expert.
  - Dynamically pins/evicts experts within hard VRAM watermarks protecting KV cache & compute buffers.
  - Predictively prefetches likely next-layer experts onto a dedicated non-blocking CUDA copy stream (`copy_stream`).
  - Adaptive MTP speculative decoding gating scales draft length based on rolling token acceptance rate.
  - Persists learned expert frequency profiles under `./profiles/expert_profile.json` for instant warm start.
- **On-Demand 27-Layer Vision Encoder:** Loaded only when images arrive so pure text decode keeps full VRAM budget for MoE experts.

## Build, Pack & Run
```bash
# 1. Build packer, engine, server, and unit tests
./build.sh

# 2. Pack /mnt/Daten/Agnes3.1 -> /mnt/Daten/Agnes3.1-pack
./pack.sh

# 3. Run unit tests
./build/agnes-tests

# 4. Start server + WebUI on http://127.0.0.1:8080
./start.sh
```

## Endpoints (`127.0.0.1:8080`)
- **WebUI:** `GET /`
- **OpenAI:** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`
- **Anthropic:** `POST /v1/messages`
- **Responses:** `POST /v1/responses`
- **Strata-parity ops:** `GET /health`, `/healthz`, `/ready`, `/readyz`, `/api/info`, `/v1/status`, `/metrics`, `/api/telemetry`, `/api/telemetry/stream`
- **Controls:** `POST /api/control/mtp`, `GET /api/profile`, `POST /api/profile/save`, `POST /api/profile/reset`
