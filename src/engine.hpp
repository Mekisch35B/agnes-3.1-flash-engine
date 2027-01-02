#pragma once

#include "common.hpp"
#include "expert_reader.hpp"
#include "json.hpp"
#include "json_grammar.hpp"
#include "mtp_gate.hpp"
#include "ngram_store.hpp"
#include "pack_format.hpp"
#include "quant.hpp"
#include "residency.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"

#include <atomic>
#include <condition_variable>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace agnes {

struct EngineConfig {
    std::string model_dir; // set with --model-dir or AGNES_MODEL_DIR
    std::string pack_dir;  // set with --pack-dir or AGNES_PACK_DIR
    std::string ngram_path; // empty -> pack_dir/ngram.bin
    std::string profile_path = "profiles/expert_profile.json";
    int max_ctx = 8192;
    size_t ngram_cache_mb = 512;
    int vram_safety_mb = 256;
    int prefetch_per_layer = 0;
    uint64_t rebalance_interval = 64;
    bool enable_mtp = true;
    bool force_cpu_ram_experts = false;
    // CPU fallback for cold experts (SSD-backed) and optional share of RAM misses.
    bool cpu_fallback = true;
    int cpu_fallback_frac_pct = 0;
    // Adaptive swap policy (decayed score gain threshold + async overlap).
    float adapt_min_gain = 0.5f;
    int adapt_swaps = 512;
    bool adapt_async = true;
    // Prefetch previous-token routed experts directly into the VRAM cache at decode token start.
    // 96 matches the help text default and cuts demand-miss copies per decode token.
    int promote_per_token = 96;
    bool use_cuda_graphs = true;
    // Number of recent prompt states kept for prefix reuse (each costs ~300 MB RAM).
    int prompt_cache_slots = 3;
    // Cap the host-RAM expert slots (-1 = auto). Lower values move more experts to the SSD tier.
    int expert_ram_slots = -1;
    // Chunk size for batched prompt prefill (1 disables batching, max 8).
    int prefill_batch_max = 8;
};

struct GenerateParams {
    int max_new_tokens = 512;
    float temperature = 1.0f;
    float top_p = 0.95f;
    int top_k = 20;
    std::vector<int> stop_token_ids = {kTokImEnd, kTokEndOfText};
    std::vector<float> extra_image_embeds; // optional flattened [num_img_tok * 2048]
    std::vector<int> image_token_positions; // prompt positions that receive vision embeds
    std::vector<std::array<int, 3>> mrope_positions; // optional 3D (t,h,w) per prompt token

    // Repetition / loop control (llama.cpp-style penalties + DRY).
    float repeat_penalty = 1.0f;      // >1.0 penalizes tokens already in the window; 1.0 = off (llama.cpp default)
    float frequency_penalty = 0.0f;   // per-occurrence penalty; 0.0 = off
    float presence_penalty = 0.0f;    // once-per-token penalty; 0.0 = off
    int penalty_last_n = 256;         // window for repeat/frequency/presence penalties
    float dry_multiplier = 0.0f;      // DRY penalty multiplier; 0.0 = off (llama.cpp default)
    float dry_base = 1.75f;           // DRY exponential base (llama.cpp default)
    int dry_allowed_length = 2;       // repeats longer than this get DRY penalty
    int dry_penalty_last_n = 256;     // window scanned for repeated suffixes

    // Reasoning budget (llama.cpp-style): force </think> when the thinking
    // block reaches this many generated tokens. -1 = unrestricted, 0 = immediate end.
    int reasoning_budget = 256;
    // Constrain output to a single valid JSON value (response_format json_object).
    bool json_mode = false;
};

struct GenerateStats {
    int prompt_tokens = 0;
    int completion_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double tokens_per_sec = 0.0;
    std::string finish_reason = "stop";
};

class AgnesEngine {
public:
    AgnesEngine() = default;
    ~AgnesEngine();

    bool load(const EngineConfig& cfg, std::string* err = nullptr);
    void shutdown();

    bool is_ready() const { return ready_.load(); }
    const AgnesTokenizer& tokenizer() const { return tokenizer_; }
    VisionEncoder& vision() { return vision_; }
    ResidencyController& residency() { return residency_; }
    MtpGateController& mtp_gate() { return mtp_gate_; }
    const EngineConfig& config() const { return cfg_; }

    // Synchronous / streaming token generation.
    // on_token returns false to cancel generation early.
    GenerateStats generate(
        const std::vector<int>& prompt_ids,
        const GenerateParams& params,
        std::function<bool(int token_id)> on_token);

    // Operational & live telemetry JSON (for /metrics, /api/telemetry, /api/telemetry/stream, WebUI)
    JsonValue telemetry_json() const;
    JsonValue info_json() const;

    bool save_profile(std::string* err = nullptr);
    void reset_profile();

    // Persistent warm prefix cache for the fixed Claude Code system+tools block.
    // Lets a new session restore the precomputed KV/recurrent state instead of
    // re-prefilling several thousand prompt tokens token-by-token.
    bool prewarm_prefix(const std::vector<int>& prefix_ids);
    bool save_prefix_cache(const std::string& path, std::string* err = nullptr) const;
    bool load_prefix_cache(const std::string& path, std::string* err = nullptr);

    // Prompt state cache spill: save recent prompt states to disk and load them at startup.
    // Lets a restart keep the prompt cache (tiered RAM + SSD prefix cache).
    bool save_prompt_cache(const std::string& path, std::string* err = nullptr) const;
    bool load_prompt_cache(const std::string& path, std::string* err = nullptr);

private:
    struct GpuTensor {
        void* ptr = nullptr;
        PackDtype dtype = PackDtype::F32;
        uint64_t nbytes = 0;
    };

    struct LayerGpuState {
        // Logical layer state (each of 48 layers keeps its OWN state — including layers 16-27!)
        float* d_delta_state = nullptr;   // [32, 128, 128] FP32 (linear layers)
        float* d_conv_state = nullptr;    // [8192, 3] FP32 (linear layers)
        __half* d_k_cache = nullptr;      // [max_ctx, 512] FP16 (sparse attn layers)
        __half* d_v_cache = nullptr;      // [max_ctx, 512] FP16
        float* d_ind_tail_k = nullptr;    // [4, 128] FP32
        int* d_ind_tail_pos = nullptr;    // [12] int32
        float* d_ind_comp_k = nullptr;    // [max_ctx/4, 128] FP32
        float* d_ind_scores = nullptr;    // [max_ctx/4] FP32
        int* d_ind_topk = nullptr;        // [512] int32
        int* d_ind_nsel = nullptr;        // [1] int32
    };

    struct VramCacheSlot {
        int phys_slot = -1; // 0..40, or -1 if empty
        int exp_id = -1;    // 0..255
        void* d_ptr = nullptr; // kQ4ExpertBytes in GPU pool
    };

    // Cached weight pointers per physical layer (avoids string lookups per token).
    struct LayerWeights {
        const float* attn_hc_norm = nullptr;
        const float* attn_hc_inject = nullptr;
        const BlockQ8_0* attn_hc_down = nullptr;
        const BlockQ8_0* attn_hc_up = nullptr;
        const float* mlp_hc_norm = nullptr;
        const float* mlp_hc_inject = nullptr;
        const BlockQ8_0* mlp_hc_down = nullptr;
        const BlockQ8_0* mlp_hc_up = nullptr;
        const BlockQ8_0* lin_qkv = nullptr;
        const BlockQ8_0* lin_z = nullptr;
        const BlockQ8_0* lin_out = nullptr;
        const float* lin_a = nullptr;
        const float* lin_b = nullptr;
        const float* lin_conv_w = nullptr;
        const float* lin_A_log = nullptr;
        const float* lin_dt_bias = nullptr;
        const float* lin_norm = nullptr;
        const BlockQ8_0* q_proj = nullptr;
        const BlockQ8_0* k_proj = nullptr;
        const BlockQ8_0* v_proj = nullptr;
        const BlockQ8_0* o_proj = nullptr;
        const BlockQ8_0* ind_qk = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* ind_q_norm = nullptr;
        const float* ind_k_norm = nullptr;
        const float* router = nullptr;
        const BlockQ8_0* sh_gate = nullptr;
        const BlockQ8_0* sh_up = nullptr;
        const BlockQ8_0* sh_down = nullptr;
        const float* sh_gate_w = nullptr;
        const BlockQ8_0* ple_key = nullptr;
        const BlockQ8_0* ple_value = nullptr;
        const float* ple_norm_key = nullptr;
        const float* ple_norm_query = nullptr;
        const float* ple_norm_conv = nullptr;
        const float* ple_conv_w = nullptr;
    };
    std::vector<LayerWeights> lw_; // indexed by physical slot
    const float* final_hc_norm_ = nullptr;
    const BlockQ8_0* final_hc_down_ = nullptr;
    const BlockQ8_0* final_hc_up_ = nullptr;
    const BlockQ8_0* lm_head_ = nullptr;

    EngineConfig cfg_;
    std::atomic<bool> ready_{false};
    std::mutex infer_mu_;
    std::mutex profile_mu_;

    AgnesTokenizer tokenizer_;
    NgramStore ngram_;
    VisionEncoder vision_;
    ResidencyController residency_;
    MtpGateController mtp_gate_;

    cudaStream_t compute_stream_ = nullptr;
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t wait_evt_a_ = nullptr;
    cudaEvent_t wait_evt_b_ = nullptr;

    // Dense GPU weights (flat allocation + name lookup)
    uint8_t* d_dense_blob_ = nullptr;
    uint64_t dense_gpu_bytes_ = 0;
    std::unordered_map<std::string, GpuTensor> dense_tensors_;
    std::vector<BlockQ8_0> cpu_embed_tokens_; // [248320 * 2048 / 32] Q8_0 in host RAM

    // Optional MTP dense weights on GPU
    bool has_mtp_ = false;
    uint8_t* d_mtp_blob_ = nullptr;
    std::unordered_map<std::string, GpuTensor> mtp_tensors_;
    __half* d_mtp_k_cache_ = nullptr;
    __half* d_mtp_v_cache_ = nullptr;
    int mtp_kv_len_ = 0; // valid MTP cache slots written in the current request
    float* d_mtp_ind_tail_k_ = nullptr;
    int* d_mtp_ind_tail_pos_ = nullptr;
    float* d_mtp_ind_comp_k_ = nullptr;
    float* d_mtp_ind_scores_ = nullptr;
    int* d_mtp_ind_topk_ = nullptr;
    int* d_mtp_ind_nsel_ = nullptr;

    // PLE host/device state (logical layer 1)
    float* d_ple_conv_state_ = nullptr; // [8192, 9] FP32
    float* h_ple_buf_ = nullptr; // pinned host buffer [kPleEmbedDim]
    float* d_ple_in_ = nullptr;

    // Logical layer states (48)
    std::vector<LayerGpuState> states_;
    uint64_t kv_state_bytes_ = 0;

    // Experts storage: SSD fd + optional host RAM pool + GPU VRAM cache pool
    int experts_fd_ = -1;
    ExpertBlobHeader exp_hdr_{};
    uint8_t* h_experts_ram_ = nullptr;      // pinned/host RAM cache (all or top slots)
    size_t h_experts_ram_bytes_ = 0;
    int h_experts_cached_slots_ = 0;
    bool h_experts_pinned_ = false;
    std::vector<std::pair<void*, size_t>> pinned_chunks_;

    uint8_t* d_expert_pool_ = nullptr;
    int num_vram_cache_slots_ = 0;
    std::vector<VramCacheSlot> vram_slots_;
    // Per-swap async completion: slot is pending until this event finishes
    std::vector<cudaEvent_t> vram_ready_evt_;
    std::vector<uint8_t> vram_pending_;
    cudaEvent_t rebalance_evt_ = nullptr;
    cudaEvent_t sample_evt_ = nullptr;
    int* h_sample_ = nullptr; // pinned host sample result
    cudaEvent_t cpu_upload_evt_ = nullptr;
    cudaEvent_t topk_evt_ = nullptr;
    int8_t* d_xq_ = nullptr;   // quantized GEMV input (max 8192 int8)
    float* d_xdq_ = nullptr;   // per-32-block input scales (max 256)
    int* d_pos_args_ = nullptr; // device [pos_t, pos_h, pos_w, seq_pos] for graph-captured sparse layers
    int* h_pos_args_ = nullptr; // pinned host copy of the same 4 ints
    // CUDA graphs: one launch for each hyper-connection block, shared expert and DeltaNet block.
    cudaStream_t cap_stream_ = nullptr;
    std::vector<cudaGraphExec_t> g_attn_front_;
    std::vector<cudaGraphExec_t> g_mlp_front_;
    std::vector<cudaGraphExec_t> g_shared_;
    std::vector<cudaGraphExec_t> g_delta_;
    bool use_graphs_ = false;
    void build_cuda_graphs();
    // (phys_slot * 256 + exp_id) -> cache slot index or -1
    std::vector<int> vram_lookup_;
    // Staging ring in GPU VRAM for on-demand misses & predictive prefetches
    static constexpr int kStagingSlots = 64;
    static constexpr int kPrefillBatchCap = 8;
    // Batched prompt prefill buffers (lazy allocation).
    bool batch_init_ = false;
    bool ensure_batch_buffers();
    void prefill_batch(const std::vector<int>& prompt_ids, int start, int T, bool compute_logits);
    float *b_h_ = nullptr, *b_h_norm_ = nullptr, *b_hc_down_ = nullptr, *b_hc_up_ = nullptr, *b_hc_inj_ = nullptr;
    float *b_x_ = nullptr, *b_x_mlp_ = nullptr, *b_hc_down_mlp_ = nullptr, *b_hc_inj_mlp_ = nullptr;
    float *b_qkv_ = nullptr, *b_z_ = nullptr, *b_a_ = nullptr, *b_b_ = nullptr, *b_conv_ = nullptr;
    float *b_attn_out_ = nullptr, *b_block_out_ = nullptr;
    float *b_attn_q_ = nullptr, *b_attn_k_ = nullptr, *b_attn_v_ = nullptr, *b_attn_norm_ = nullptr, *b_gate_ = nullptr;
    float *b_router_logits_ = nullptr, *b_moe_out_ = nullptr, *b_sh_gate_ = nullptr, *b_sh_sg_ = nullptr;
    float *b_ple_in_ = nullptr, *b_ple_k_ = nullptr, *b_ple_v_ = nullptr, *b_ple_kn_ = nullptr;
    float *b_ple_qn_ = nullptr, *b_ple_gv_ = nullptr, *b_ple_gvn_ = nullptr, *b_ple_out_ = nullptr;
    int* b_topk_idx_ = nullptr; float* b_topk_w_ = nullptr;
    int8_t *b_xq_ = nullptr, *b_int_xq_ = nullptr;
    float *b_dx_ = nullptr, *b_dx2_ = nullptr, *b_int_dx_ = nullptr;
    float* b_exp_inter_ = nullptr;
    float *b_cpu_out_ = nullptr, *b_h_cpu_out_ = nullptr;
    uint8_t** b_exp_ptrs_ = nullptr;
    int *b_csr_off_ = nullptr, *b_assign_tok_ = nullptr; float* b_assign_w_ = nullptr;
    int* b_h_topk_idx_ = nullptr; float *b_h_topk_w_ = nullptr, *b_h_x_ = nullptr, *b_h_moe_ = nullptr;
    uint8_t** b_h_exp_ptrs_ = nullptr; int* b_h_csr_off_ = nullptr; int* b_h_assign_tok_ = nullptr; float* b_h_assign_w_ = nullptr;
    // Grammar-constrained decoding state and mask buffers.
    JsonGrammar json_grammar_;
    std::vector<uint8_t> grammar_mask_;
    uint8_t* d_grammar_mask_ = nullptr;
    // Pipelined SSD reader: parallel preads into aligned pinned host buffers.
    ExpertReader ssd_reader_;
    struct SsdPending {
        int phys = -1;
        int exp = -1;
        int req = -1;
        bool demand = false;
    };
    std::vector<SsdPending> ssd_pending_;
    std::array<int, kStagingSlots> staging_host_req_{};
    std::array<cudaEvent_t, kStagingSlots> staging_upload_done_{};
    bool submit_ssd_read(int phys_slot, int exp_id, bool demand);
    void flush_ssd_reads(bool wait_demand_only);
    static constexpr int kAttnSplits = 8;
    uint8_t* d_staging_pool_ = nullptr;
    int staging_cursor_ = 0;
    std::array<std::pair<int, int>, kStagingSlots> staging_tag_{}; // (phys_slot, exp_id)
    std::array<cudaEvent_t, kStagingSlots> staging_ready_{};
    std::array<cudaEvent_t, kStagingSlots> staging_free_{};

    // Scratch activation buffers on GPU
    float* d_h_ = nullptr;         // [8192] 4-stream residual
    float* d_h_norm_ = nullptr;    // [8192]
    float* d_hc_down_ = nullptr;   // [256]
    float* d_hc_up_ = nullptr;     // [8192]
    float* d_hc_inj_ = nullptr;    // [4]
    float* d_x_ = nullptr;         // [2048] mixed block input
    float* d_block_out_ = nullptr; // [2048]
    float* d_qkv_ = nullptr;       // [8192]
    float* d_conv_out_ = nullptr;  // [8192]
    float* d_z_ = nullptr;         // [4096]
    float* d_a_ = nullptr;         // [32]
    float* d_b_ = nullptr;         // [32]
    float* d_attn_q_ = nullptr;    // [8192] (q + gate)
    float* d_attn_k_ = nullptr;    // [512]
    float* d_attn_v_ = nullptr;    // [512]
    float* d_attn_out_ = nullptr;  // [4096]
    float* d_attn_scratch_ = nullptr; // [kAttnNumQHeads * kAttnSplits * (2 + kAttnHeadDim)]
    float* d_ind_qk_ = nullptr;    // [640]
    float* d_moe_out_ = nullptr;   // [2048]
    float* d_sh_gate_ = nullptr;   // [512]
    float* d_sh_up_ = nullptr;     // [512]
    float* d_sh_out_ = nullptr;    // [2048]
    float* d_sh_sg_ = nullptr;     // [1]
    float* d_exp_inter_ = nullptr; // [512]
    float* d_expert_inter8_ = nullptr; // [8 * 512] batched expert intermediate
    float* d_router_logits_ = nullptr; // [256]
    int* d_topk_idx_ = nullptr;    // [8]
    float* d_topk_w_ = nullptr;    // [8]
    float* d_logits_ = nullptr;    // [248320]
    int* d_argmax_ = nullptr;      // [1]
    float* d_sample_v_ = nullptr;  // [64 * 32] sampler candidate values
    int* d_sample_i_ = nullptr;    // [64 * 32] sampler candidate indices
    float* d_ple_k_ = nullptr;     // [8192]
    float* d_ple_kn_ = nullptr;    // [8192]
    float* d_ple_qn_ = nullptr;    // [8192]
    float* d_ple_v_ = nullptr;     // [2048]
    float* d_ple_gv_ = nullptr;    // [8192]
    float* d_ple_gvn_ = nullptr;   // [8192]
    float* d_mtp_h_ = nullptr;     // [8192]
    float* d_mtp_e_ = nullptr;     // [2048]
    float* d_mtp_x_ = nullptr;     // [2048]
    float* d_mtp_mix_ = nullptr;   // [2048]

    std::vector<float> h_logits_;
    float* h_embed_tmp_ = nullptr; // pinned host buffer [kHiddenSize]
    float* h_cpu_x_ = nullptr;     // pinned host input copy for CPU experts
    float* h_cpu_out_ = nullptr;   // pinned host accumulator for CPU experts
    std::vector<float> cpu_parts_;          // [8 * kHiddenSize] scratch for CPU experts
    std::vector<std::vector<uint8_t>> cpu_expert_tmp_; // fallback buffers for SSD-backed experts
    std::vector<uint8_t> ssd_fallback_buf_;            // reusable buffer for GPU SSD demand miss
    uint32_t cpu_frac_rr_ = 0;
    uint32_t cpu_frac_rr_b_ = 0;

    // Persistent helper thread for overlapping PLE n-gram lookup with layer 0
    std::thread ple_thread_;
    std::mutex ple_mu_;
    std::condition_variable ple_cv_;
    std::condition_variable ple_done_cv_;
    bool ple_stop_ = false;
    bool ple_busy_ = false;
    int ple_p2_ = 0;
    int ple_p1_ = 0;
    int ple_curr_ = 0;
    void start_ple_worker();
    void stop_ple_worker();
    void dispatch_ple_lookup(int prev2_id, int prev1_id, int curr_id);
    void wait_ple_lookup();

    // Cached pointers for MTP draft layer (avoids ~25 hash lookups per draft token)
    struct MtpWeights {
        const float* pre_fc_norm_embed = nullptr;
        const float* pre_fc_norm_hidden = nullptr;
        const float* mix_hc_norm = nullptr;
        const BlockQ8_0* mix_hc_down = nullptr;
        const BlockQ8_0* mix_hc_up = nullptr;
        const BlockQ8_0* fc_embed = nullptr;
        const BlockQ8_0* fc_hidden = nullptr;
        const float* attn_hc_norm = nullptr;
        const BlockQ8_0* attn_hc_down = nullptr;
        const BlockQ8_0* attn_hc_up = nullptr;
        const float* attn_hc_inject = nullptr;
        const BlockQ8_0* q_proj = nullptr;
        const BlockQ8_0* k_proj = nullptr;
        const BlockQ8_0* v_proj = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const BlockQ8_0* o_proj = nullptr;
        const float* mlp_hc_norm = nullptr;
        const BlockQ8_0* mlp_hc_down = nullptr;
        const BlockQ8_0* mlp_hc_up = nullptr;
        const float* mlp_hc_inject = nullptr;
        const float* router = nullptr;
        const BlockQ8_0* sh_gate = nullptr;
        const BlockQ8_0* sh_up = nullptr;
        const BlockQ8_0* sh_down = nullptr;
        const float* sh_sg = nullptr;
    };
    MtpWeights mtp_w_{};
    void build_mtp_weight_cache();
    int* h_topk_idx_ = nullptr;    // pinned host top-k indices
    float* h_topk_w_ = nullptr;    // pinned host top-k weights
    float* d_cpu_out_ = nullptr;   // device buffer [kHiddenSize] for CPU expert output

    // Repetition penalty state (recent tokens + device/host penalty entries)
    static constexpr int kMaxPenaltyHistory = 1024;
    static constexpr int kMaxPenaltyEntries = kMaxPenaltyHistory;
    std::vector<int> pen_tokens_;
    std::vector<uint8_t> tok_is_breaker_;
    int* d_pen_ids_ = nullptr;
    int* d_pen_counts_ = nullptr;
    float* d_pen_dry_ = nullptr;
    int* h_pen_ids_ = nullptr;
    int* h_pen_counts_ = nullptr;
    float* h_pen_dry_ = nullptr;
    void reset_penalty_history(const std::vector<int>& prompt_ids, int n_prompt, const GenerateParams& params);
    void apply_sampling_penalties(const GenerateParams& params);

    // Prefix state cache: recent prompt states (KV/recurrent state after prompt prefill).
    // More than one slot lets a user switch back to an earlier chat without a full re-prefill.
    struct PromptStateCache {
        std::vector<int> ids;
        std::vector<uint8_t> state;
        uint64_t image_sig = 0; // image embeddings this state was built with
        uint64_t stamp = 0;     // last use, for eviction
    };
    std::vector<PromptStateCache> prompt_cache_;
    uint64_t prompt_cache_tick_ = 1;
    std::vector<int> sys_prefix_ids_;
    std::vector<uint8_t> sys_prefix_state_;

    // Live runtime metrics
    std::atomic<int> active_ctx_len_{0};
    std::atomic<int> prompt_cache_used_{0};
    std::atomic<double> last_tps_{0.0};
    std::atomic<double> last_ttft_ms_{0.0};
    std::atomic<uint64_t> total_tokens_gen_{0};
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_ssd_expert_reads_{0};
    std::atomic<uint64_t> total_ram_expert_reads_{0};
    std::atomic<uint64_t> total_cpu_experts_{0};
    // Optional GPU phase timing (AGNES_TRACE=1): attention block, MLP/router/shared block, expert block.
    bool trace_ = false;
    cudaEvent_t trace_ev_[kNumLogicalLayers][7] = {};
    double trace_ms_[9] = {};
    double trace_tokens_ = 0.0;
    double trace_copies_ = 0.0;
    double trace_misses_ = 0.0;
    bool trace_this_ = false;
    uint64_t last_profile_save_us_ = 0;
    // Previous token routing per logical layer, used to promote likely-needed experts at token start.
    std::array<std::array<int32_t, kNumExpertsPerTok>, kNumLogicalLayers> last_topk_{};
    std::array<uint8_t, kNumLogicalLayers> last_topk_valid_{};
    bool decode_phase_ = false;
    void promote_last_token();
    void apply_swaps(const std::vector<SwapDecision>& swaps, bool wait_compute);
    std::string gpu_name_ = "NVIDIA GPU";
    size_t vram_total_bytes_ = 0;

    // Helpers
    bool load_dense_blob(const std::string& path, bool is_mtp, std::string* err);
    bool init_kv_and_states(std::string* err);
    bool init_expert_tiers(std::string* err);
    void reset_conversation_state();
    void snapshot_state(std::vector<uint8_t>& out) const;
    bool restore_state(const std::vector<uint8_t>& in);
    size_t state_bytes() const;

    const BlockQ8_0* tq8(const std::string& name, bool mtp = false) const;
    const float* tf32(const std::string& name, bool mtp = false) const;

    void embed_token_to_gpu(int token_id, float* d_out);
    // Returns device pointer to expert weights (either resident VRAM slot or async-loaded staging slot)
    void release_staging_slot(int slot);
    const uint8_t* fetch_expert_gpu(int phys_slot, int exp_id, bool& was_resident, bool& was_prefetched);
    void issue_async_prefetch(int phys_slot, int exp_id);
    void apply_rebalance_swaps();
    void load_expert_bytes_to_host(int phys_slot, int exp_id, uint8_t* dst, bool& from_ram);

    // Single-token full 48-layer forward step (writes logits to d_logits_ if compute_logits=true)
    void build_layer_weight_cache();
    void forward_token(
        int prev2_id, int prev1_id, int curr_id,
        int seq_pos, int pos_t, int pos_h, int pos_w,
        const float* override_embed_host,
        bool compute_logits);

    // Optional single-step MTP draft token prediction from d_h_ + next token embedding
    int mtp_draft_token(int prev_tok_id, int seq_pos);

    int sample_token(const GenerateParams& params, uint64_t& rng_state);
};

} // namespace agnes
