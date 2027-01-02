# Agnes-3.1-Flash Engine — Audit Findings

Audit of all source files in `src/`, plus build/start/pack scripts.
All actionable findings have been fixed. Remaining notes are design choices.

## Round 1 fixes

### 1. CPU-fallback experts used the wrong expert weights and indices (HIGH) — FIXED
`src/engine.cpp`, `forward_token` CPU-expert block.
`is_cpu[k]` flags the routed top-k positions that run on the CPU, but the
helper loop built `e_host[c]` from `h_idx[c]` and used `h_w[c]` instead of the
matching `h_idx[cpu_k[c]]` / `h_w[cpu_k[c]]`. When the CPU expert was not at
index 0 (the normal case), the host computed a different expert than the one
the router selected, and used the wrong weight. The `n_cpu == 1` fast path
also always used `h_w[0]`.
**Fix:** map CPU slot `c` to its routed index `k` through `cpu_k[]` and use
`h_idx[k]` and `h_w[k]` everywhere, including the single-expert path.

### 2. Staging-ring overwrite race on the GPU copy stream (HIGH) — FIXED
`src/engine.cpp`, `fetch_expert_gpu` and `issue_async_prefetch`.
The 64-slot staging ring is overwritten on `copy_stream_` without waiting for
`compute_stream_` to finish reading the old contents of that slot. A token
causes hundreds of expert misses (48 layers x up to 8 experts), so the ring
wraps within one forward pass and a running kernel can read a half-overwritten
expert.
**Fix:** added a `staging_free_` event per staging slot. Before writing a slow
slot, record the event on `compute_stream_` and make `copy_stream_` wait for
it. The SSD-backed demand path now also synchronizes before overwriting and
uses a synchronous `cudaMemcpy` instead of an unstreamed `cudaMemcpyAsync`.

### 3. `ResidencyController::load_profile` kept stale expert tables (MEDIUM) — FIXED
`src/residency.cpp`.
Loading a profile did not clear `count_`, `ewma_`, `last_step_` and `recent_`.
Calling `load_profile` on a non-empty controller merged old and new data.
**Fix:** clear those tables before applying the loaded profile.

### 4. Profile save used a shell command and non-atomic write (MEDIUM) — FIXED
`src/residency.cpp` `save_profile` and `src/engine.cpp` `save_profile`.
- `mkdir -p` was run through `std::system()` with the configured path
  concatenated into the shell command (shell injection risk).
- A crash during write left a truncated profile file.
- Concurrent `/api/profile/save` and per-request auto-save could interleave
  writes to the same file.
**Fix:** replaced the shell call with `std::filesystem::create_directories`,
write to `path + ".tmp"` and rename over the target, and added a
`profile_mu_` mutex in `AgnesEngine::save_profile`.

### 5. Vision encoder was not thread-safe for concurrent image requests (HIGH) — FIXED
`src/vision.hpp`, `src/vision.cpp`.
HTTP connections run in detached threads and call `vision().encode_data_uri()`
before taking the inference lock. That method loads the blob, uses it, then
calls `unload()`; a second thread could unload it while the first thread was
still reading it.
**Fix:** added a recursive mutex in `VisionEncoder` and locked `init`,
`unload` and `encode_data_uri`.

### 6. Signal handler did unsafe work and needed a mutex (MEDIUM) — FIXED
`src/main.cpp`.
The SIGINT/SIGTERM handler called `save_profile()`, which opens files and takes
the residency mutex. Doing that from a signal handler can deadlock or corrupt
state. `main()` already saves the profile after the server stops.
**Fix:** the handler now only calls `server.stop()`; profile save stays in the
normal path in `main()`.

### 7. N-gram hash divided by a zero vocab size on a bad header (MEDIUM) — FIXED
`src/ngram_store.cpp` `compute_ngram_ids`.
If `ngram.bin` has a missing/zero `head_vocab_sizes` entry, `py_mod(mix, vsz)`
divides by zero.
**Fix:** guard `vsz <= 0` and return row 0 for that head.

### 8. Missing readiness checks on three inference endpoints (LOW) — FIXED
`src/http_server.cpp`.
`/v1/completions`, `/v1/messages` and `/v1/responses` returned an empty 200
response while the engine was still loading, unlike `/v1/chat/completions`
which returns 503.
**Fix:** added the same `engine_.is_ready()` -> 503 guard to all three.

### 9. Anthropic non-stream `stop_reason` ignored token length (LOW) — FIXED
`src/http_server.cpp` `handle_anthropic_messages`.
A response cut off by `max_tokens` was always reported as `end_turn`.
**Fix:** report `max_tokens` when `finish_reason == "length"`.

### 10. Tool-call ID counter was not thread-safe (LOW) — FIXED
`src/chat_encoder.cpp` `parse_assistant_response`.
`static int call_counter` was incremented from concurrent HTTP handler threads.
**Fix:** changed it to `std::atomic<int>`.

### 11. Shutdown leaked CUDA objects (LOW) — FIXED
`src/engine.cpp` `shutdown`.
Captured CUDA graph execs, `cap_stream_`, `topk_evt_`, trace events and staging
events were not destroyed.
**Fix:** destroy all of them in `shutdown()`.

## Round 2 fixes

### 12. MTP KV cache read uninitialized or stale memory (HIGH) — FIXED
`src/engine.cpp` `mtp_draft_token`, `reset_conversation_state`.
The MTP KV cache is never filled during prefill. The old draft code stored and
attended at `seq_pos`, so attention read prompt positions that were never
written this request, and skipped positions left gaps.
**Fix:** the MTP cache now uses its own contiguous slot counter
`mtp_kv_len_` (reset per request). Each draft writes slot `mtp_kv_len_` and
attends over slots `0..mtp_kv_len_`, so it only reads memory written in the
current request. On a very long generation the window restarts at slot 0.
Note: the MTP draft is used only for gate telemetry and never skips a forward
pass, so output tokens were never affected. Draft acceptance will still be
limited because prompt context is not in the MTP cache; adding prompt context
would need the model's exact MTP prefill convention.

### 13. Profile saved on every request (MEDIUM) — FIXED
`src/engine.cpp` `generate`.
`save_profile()` ran under the inference lock after every request.
**Fix:** auto-save is throttled to at most once per 30 seconds. The explicit
`/api/profile/save` call and the normal shutdown path still save immediately.

### 14. `NgramStore` cache metric was an estimate (LOW) — FIXED
`src/ngram_store.cpp` / `.hpp`.
`cache_used_bytes` was `min(cap, ssd_reads * slot_size)`.
**Fix:** added an atomic count of occupied cache entries, updated when an empty
slot is filled and reset on open/close. Telemetry reports the true used bytes.

### 15. `MtpGateController::max_draft_` was stored but never used (LOW) — FIXED
`src/mtp_gate.hpp`.
**Fix:** `max_draft_len` now caps drafting. `0` disables drafts and any value
`>= 1` enables the one draft token the engine can verify. Both
`recommended_draft_len()` and `next_draft_len()` honor it.

### 16. Image decode used a shell command and temp files (MEDIUM) — FIXED
`src/vision.cpp`.
`decode_and_preprocess_image` built a `python3` shell command with `std::system`
and wrote the base64 image to `/tmp`.
**Fix:** the image is now sent to a `python3` child over a pipe (stdin/stdout)
started with `fork`/`exec`, with no shell and no temp files. `SIGPIPE` is
ignored in `main()` so a failed child cannot kill the server. The decode still
needs a local `python3` with PIL installed, but there is no shell injection and
no temp-file cleanup issue. Dimensions are validated before use.

### 17. Anthropic history dropped `tool_use` and `thinking` blocks (MEDIUM) — FIXED
`src/http_server.cpp`.
`parse_content_field` only handled text, images and `tool_result`, so assistant
`tool_use` calls and `thinking` blocks in Anthropic message history were lost.
**Fix:** added `parse_anthropic_message`, which maps `thinking` to
`reasoning_content` and `tool_use` to the chat encoder's `tool_calls` format.

### 18. No repetition control and no reasoning budget (HIGH) — FIXED
`src/engine.cpp`, `src/engine.hpp`, `src/kernels.cu`, `src/http_server.cpp`.
Thinking mode could fall into a self-checking loop in `reasoning_content` and
spend the whole `max_tokens` budget without ending the thinking block or
producing `content`. There were no repetition penalties. Adapted from the
installed llama.cpp source:

- **Penalty sampler** (`llama_sampler_penalties_apply`): recent-token window
  (prompt tail + generated tokens), sign-aware repeat penalty, frequency and
  presence penalties. Applied on GPU with `k_apply_sampling_penalties` before
  top-k/top-p/temperature sampling.
- **DRY suffix penalty** (`llama-sampler.cpp` Z-algorithm): penalizes tokens
  that would continue a repeated token sequence. Newline, colon, quote, star
  and special tokens act as sequence breakers.
- **Reasoning budget** (`common/reasoning-budget.cpp` state machine): when the
  prompt ends in ` thinking`, count generated thinking tokens and force
  `</think>` when the budget expires, keeping at least 32 tokens for the answer.

Defaults: `repeat_penalty=1.0` (off), `dry_multiplier=0.0` (off),
`dry_base=1.75`, `dry_allowed_length=2`, penalty window 256,
`reasoning_budget` by effort (`low` 512, `medium` 1024, `high` 2048, `xhigh` 4096;
`-1` = unrestricted, `0` = end thinking immediately). The engine reserves a
quarter of the reply budget (64..2048 tokens) for the answer. The earlier fixed
256-token cap cut xhigh thinking mid-sentence and hurt long code answers.
The WebUI now defaults to 8192 max tokens and shows a warning when a reply stops
at the token limit.
The penalty samplers follow llama.cpp's defaults and are off unless requested.
A quality test showed that enabling them by default degraded math and code
answers, while the reasoning budget alone stops the thinking loop. All are overridable per request
with `repeat_penalty` / `repetition_penalty`, `frequency_penalty`,
`presence_penalty`, `penalty_last_n`, `dry_multiplier`, `dry_base`,
`dry_allowed_length`, `dry_penalty_last_n`, `reasoning_budget` /
`max_thinking_tokens` (or Anthropic `thinking.budget_tokens`).

**Verified:** rebuilt and ran `./build/agnes-tests` (all passed). Restarted the
server and sent the 3-message loop prompt with default settings (penalties off,
reasoning budget 256). Before the fix
it returned `finish_reason:"length"` with empty `content` and looping
`reasoning_content`. After the fix it returned `finish_reason:"stop"` with
non-empty `content` (276 completion tokens). A simple `2+2` prompt still
returned a correct one-sentence answer.

### 19. Low-quality output: PLE n-gram table, EOS shift and tool prompt encoding (HIGH) — FIXED
`src/quant.hpp`, `src/ngram_store.*`, `src/packer.cpp`, `src/chat_encoder.cpp`, `src/engine.cpp`, `src/kernels.*`.

- **N-gram PLE table was 4-bit**: each 128-value row used one 4-bit group scale
  (~11% rel-RMSE; int8 is ~0.65%). Changed rows to `RowQ8_NG` (fp16 scale +
  128 int8 = 130 B/row; 20.8 GB on SSD). Repacked `~/.cache/agnes/ngram.bin`
  with the new format; the loader rejects old row sizes.
- **PLE EOS shift bug**: the history shifted toward EOS too late. Fixed
  `compute_ngram_ids` to match `_shift_right_ignore_eos` exactly.
- **Tool block prompt mismatch**: `render_tools_block` used the wrong prose and
  Python-incompatible compact JSON. It now follows the official
  `encoding_agnes_moe.py` segments and `json.dumps` separators.
- **Dense matrices**: a load-time Q8->Q4 re-quantization added ~9% error to
  attention, DeltaNet, shared expert and hyper-connection weights. The engine
  now has an int8 dp4a path for Q8 dense weights, but it doubles weight bytes
  and cut decode speed from ~60 to ~43 tok/s on this machine, so the default
  stays at Q4_G32. `AGNES_DENSE_Q8=1` enables the Q8 path for quality A/B.
- **Speed work**: top-k/top-p sampling was one block scanning 248k logits
  (~1.3-1.8 ms/token). Split into a 64-block partial top-k pass plus a merge
  pass. Also added a pinned host result buffer with event spin for sampling and
  spin wait for router top-k, and set the documented `promote_per_token=96`
  default to cut demand-miss expert copies.

**Verified:** `cmake --build build` and `./build/agnes-tests` pass. With the
Q8 n-gram table, `17*23` returns `391` (was `397`), `29*47` returns `1363`,
the pipe problem returns `18 hours`, `2^10` vs `10^3` explanation is correct,
the prime function is correct, and a weather tool request emits a valid
`get_weather {"city":"Paris"}` tool call.

## Round 3 fixes (portability and runtime)

- **HTTP shutdown race**: detached request threads could still use the engine after `main()` saved the profile and destroyed it. `HttpServer` now counts active handlers and waits for them before shutdown.
- **Prefix cache size validation**: `restore_state` copied bytes based on the current context size without checking the cached size. A cache from a different `--max-ctx` or MTP layout could misalign state. It now returns false on a size mismatch and the request falls back to a normal prefill; `load_prefix_cache` rejects such files too.
- **HTTP `Content-Length`**: parsing was case-sensitive and had no size limit. It is now case-insensitive and rejects bodies over 64 MiB.
- **OpenAI streaming tool calls**: streaming chat responses dropped `<tool_call>` tokens and sent XML as plain text. Streaming now emits `tool_calls` deltas and `finish_reason: "tool_calls"`, matching the non-streaming path.
- **JSON parser**: raw control characters in strings are rejected (invalid JSON), and unpaired UTF-16 surrogates decode to U+FFFD instead of invalid UTF-8.
- **Sampling input validation**: temperature, `top_p`, and `top_k` are clamped to valid ranges.
- **Scripts**: `build.sh` now builds everything through CMake (one path, extra args are passed to CMake); `pack.sh` no longer compiles a second packer with `-march=native`; `start.sh` prefers the pack's `ngram.bin`, falls back to `~/.cache/agnes/ngram.bin`, and stops with a clear message if no ngram file exists.
- **Info and errors**: `/api/info` now reports Q8_NG for the n-gram table, and missing pack files tell the user to run `./pack.sh`.

**Verified:** built, ran `./build/agnes-tests` with `AGNES_MODEL_DIR` set (all tests passed), ran the real server on the RTX 4070 Super, and checked `/health`, `/v1/models`, `/api/info`, `/api/telemetry`, OpenAI chat (non-stream and stream), OpenAI tool calls (non-stream and stream), Anthropic messages (non-stream and stream), bad JSON (400), lowercase `content-length`, and clean SIGTERM shutdown with profile save.

## Design notes (not bugs, left unchanged)

- **Tools block placement**: `AgnesMoeChatEncoder::encode` attaches the tools
  block to message index 0 (the reasoning-effort system turn). This appears to
  match the upstream template; changing it without the reference encoder could
  break the expected prompt format.
- **MTP prompt context**: see item 12. The draft accuracy is limited by design
  until the model's MTP prefill convention is confirmed.
- **Vision decoder dependency**: image decode still requires `python3` and
  PIL (`Pillow`) on the server. No image library is vendored in this project.

## Round 4 audit (comprehensive code review & fixes — no model load)

All findings below were identified via static audit and verified via compilation + non-model-loading unit tests (`./build/agnes-tests`).

### Fixed bugs, leaks, and races

1. **`ExpertReader` buffer leak on staging ring overwrite (CRITICAL)** — `src/engine.hpp`, `src/engine.cpp`.
   - `issue_async_prefetch()` and `fetch_expert_gpu()` overwrote staging ring slots without releasing `staging_host_req_[slot]` (unlike `flush_ssd_reads()`), which under SSD-backed expert paging could permanently leak all 32 `ExpertReader` buffers until `request()` returned `-1` forever.
   - Extracted `AgnesEngine::release_staging_slot(int slot)` and called it in `flush_ssd_reads()`, `issue_async_prefetch()`, and `fetch_expert_gpu()`.
2. **Data race in `telemetry_json()` on `prompt_cache_.size()` (HIGH)** — `src/engine.hpp`, `src/engine.cpp`.
   - `telemetry_json()` read `prompt_cache_.size()` without `infer_mu_` while `generate()` / `load_prompt_cache()` mutated `prompt_cache_`.
   - Added `std::atomic<int> prompt_cache_used_{0}` updated on mutation and read lock-free in `telemetry_json()`.
3. **`FILE*` leak in `load_prefix_cache()` (HIGH)** — `src/engine.cpp`.
   - Returning `false` on `n_state != state_bytes()` skipped `std::fclose(f)`. Added `std::fclose(f)` before returning.
4. **N-gram EOS shift boundary bug (HIGH)** — `src/ngram_store.cpp`, `src/tests.cpp`.
   - `compute_ngram_ids()` omitted `curr_id == eos ||` for `s1` and `s2`, diverging from its comment and `_shift_right_ignore_eos` when the current token is EOS.
   - Fixed both `s1` and `s2` and added `test_ngram_eos_shift()` using a synthetic temporary file.
5. **Grammar dead-end handling in `sample_token()` (MEDIUM)** — `src/engine.cpp`.
   - When `json_mode` yielded `allowed == 0`, masking was skipped and unmasked sampling ran. Now returns `kTokImEnd` cleanly.
6. **Per-miss 1.77 MB heap allocation & default-stream copy in SSD expert fallback (MEDIUM)** — `src/engine.hpp`, `src/engine.cpp`.
   - Replaced the temporary `std::vector<uint8_t>` and synchronous default-stream `cudaMemcpy` in `fetch_expert_gpu()` with a reusable `ssd_fallback_buf_` member and `cudaMemcpyAsync(..., compute_stream_)`.
7. **Redundant `snapshot_state()` on exact prompt cache hit (MEDIUM)** — `src/engine.cpp`.
   - Skipped the expensive GPU-to-CPU state snapshot when `restored && prefill_from == n_prompt`.
8. **`ExpertReader` busy-spin and double lock (MEDIUM)** — `src/expert_reader.hpp`, `src/expert_reader.cpp`.
   - Replaced `std::this_thread::yield()` polling in `wait()` with a `done_cv_` condition variable notified when a slot finishes reading.
   - Merged the back-to-back mutex locks in `worker_loop()`.
9. **HTTP server hardening & streaming parity (HIGH/MEDIUM)** — `src/http_server.cpp`.
   - Added a 30s `SO_RCVTIMEO` on accepted sockets so slow/stalled clients cannot leak detached handler threads forever.
   - Fixed query-string `api_key=` parsing to match exact parameter names instead of substrings like `foo_api_key=`.
   - Added trailing whitespace trimming via `trim_ows()` for `Authorization` and `X-Api-Key` headers.
   - Hoisted duplicated `flush_utf8` lambda into file-local `flush_utf8_prefix()` and reused it in OpenAI Chat, Anthropic Messages, and Responses API streaming.
   - Updated `/v1/responses` streaming to handle `kTokThinkOpen`, `kTokToolCallOpen`, and `kTokToolCallClose` so raw XML tool tags do not leak and UTF-8 sequences are not split mid-codepoint.
   - Removed the `AGNES_DUMP_REQ` debug file-write relic on `/v1/messages`.
10. **WebUI telemetry SSE auth & cleanup (MEDIUM)** — `src/webui_html.hpp`.
    - Passed `?api_key=` on `EventSource('/api/telemetry/stream')` when `API_KEY` is present so live streaming works with auth enabled.
    - Removed a no-op regex in `renderMd()`.
11. **Vision decoder bounds & PatchEmbed AVX2 (MEDIUM)** — `src/vision.cpp`.
    - Capped decoded child stdout buffer at 64 MiB and bounded `gh * gw <= 16384`.
    - Replaced the scalar inner loop in `PatchEmbed` with the existing AVX2 `dot_f32()` helper.
12. **`n_exp` bounds clamp in dp4a expert launchers (MEDIUM)** — `src/kernels.cu`.
    - Matched the non-dp4a launchers by clamping `n_exp` to `[1, 8]` in `q4_g32_experts_gate_up_xq()` and `q4_g32_experts_down_xq()` before launch.
13. **`AGNES_MAX_QUEUE` / `--max-queue` validation (LOW)** — `src/main.cpp`.
    - Avoided calling `std::getenv("AGNES_MAX_QUEUE")` twice and clamped both env and CLI values to `>= 1` so zero/negative inputs cannot wrap to `SIZE_MAX` or disable inference.

### Dead code & cleanup

- `src/engine.hpp`, `src/engine.cpp`: removed unused `g_sparse_` graph vector, removed redundant `if (phys_slot < h_experts_cached_slots_)` in `issue_async_prefetch()`, removed unused `cap` in `prefill_batch()`, updated stale `AGNES_DENSE_Q4` / `Q8_0` comments.
- `src/residency.cpp`: removed unused `cold_res`, `hot_out`, `extra_room`, and `n` allocations/variables in `compute_rebalance_swaps()`.
- `src/ngram_store.cpp`: removed redundant nested `if (fd_ < 0)` guard in `lookup_token()`.
- `src/kernels.cu`: removed unused `dot4_q8_word`, `dot8_q4_word`, and `dot4_q4_half` device helpers.
- `src/json_grammar.hpp`: removed unused `ns` variable.
- `src/chat_encoder.cpp`: removed unused `<regex>` include and added explicit `<cmath>`.

### Open items (not modified in this pass)

- `src/tests.cpp`: leftover `build/probe.cpp` / `build/probe` debug artifacts are outside `src/`.

## Round 5 improvements (latency, caching, & hygiene — pushed Round 4 as `4c5a4de`)

- **Persistent PLE lookup helper thread** (`src/engine.hpp`, `src/engine.cpp`):
  - Replaced per-token `std::thread` spawn/join in `forward_token()` with a persistent worker (`start_ple_worker()`, `dispatch_ple_lookup()`, `wait_ple_lookup()`, `stop_ple_worker()`), preserving full overlap between layer 0 compute and the SSD n-gram lookup while eliminating OS thread creation overhead every token.
- **Cached MTP draft-layer weight pointers** (`src/engine.hpp`, `src/engine.cpp`):
  - Added `MtpWeights` struct populated once in `build_mtp_weight_cache()` after loading `mtp_dense.bin`, eliminating ~25 `std::unordered_map<std::string, ...>` lookups and string concatenations per draft token in `mtp_draft_token()`. Reused cached `lm_head_`.
- **O(1) first-byte pre-filter for `json_mode`** (`src/engine.cpp`):
  - In `sample_token()`, precomputes `uint8_t first_ok[256]` once per constrained step and caches `base.can_end()`. Tokens whose leading byte cannot advance `JsonGrammar` are skipped in O(1) without copying `JsonGrammar` or calling `feed()`. Single-byte tokens with `first_ok[b] == 1` are accepted immediately without a second `feed()`.
- **Multi-instance hygiene & dead-branch cleanup** (`src/engine.hpp`, `src/engine.cpp`, `src/tokenizer.cpp`):
  - Moved function-local `static uint32_t cpu_frac_rr` / `cpu_frac_rr_b` counters into `AgnesEngine` member variables.
  - Removed the redundant single-byte `bytes_to_rank_` lookup in `AgnesTokenizer::bpe_encode_piece()`.

**Verification:**
- `cmake --build build -j"$(nproc)"` compiled all targets (`agnes-pack`, `agnes-server`, `agnes-tests`) cleanly with zero warnings.
- `./build/agnes-tests`: all CPU/synthetic tests passed (`layer_mapping`, `quant_quality`, `residency_and_mtp`, `image_positions`, `image_decode`, `expert_reader`, `ngram_eos_shift`). The synthetic GPU `Batched quantized GEMV` self-test could not allocate a CUDA context because another process on the host currently occupies `11808 / 12282 MiB` VRAM (`70%` GPU util). No model was loaded and no host process was disturbed.
