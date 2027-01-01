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
`reasoning_budget=256` (`-1` = unrestricted, `0` = end thinking immediately).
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
