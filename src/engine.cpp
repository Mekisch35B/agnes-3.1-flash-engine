#include "engine.hpp"
#include "multimodal.hpp"
#include "kernels.cuh"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <numeric>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace agnes {

// Runtime switch for A/B tests: default uses Q4_G32 for dense matrices; set AGNES_DENSE_Q8=1 to keep Q8_0.
static bool g_dense_q4 = true;

static void dense_gemv_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, cudaStream_t s) {
    if (g_dense_q4) cu::q4_g32_gemv_xq(reinterpret_cast<const BlockQ4_G32*>(W), xq, dx, y, rows, cols, s);
    else cu::q8_0_gemv_xq(W, xq, dx, y, rows, cols, s);
}
static void dense_gemv_silu_div_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, float div, cudaStream_t s) {
    if (g_dense_q4) cu::q4_g32_gemv_silu_div_xq(reinterpret_cast<const BlockQ4_G32*>(W), xq, dx, y, rows, cols, div, s);
    else cu::q8_0_gemv_silu_div_xq(W, xq, dx, y, rows, cols, div, s);
}
static void dense_gemv_sig_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, const float* gate_logit, cudaStream_t s) {
    if (g_dense_q4) cu::q4_g32_gemv_sig_xq(reinterpret_cast<const BlockQ4_G32*>(W), xq, dx, y, rows, cols, gate_logit, s);
    else cu::q8_0_gemv_sig_xq(W, xq, dx, y, rows, cols, gate_logit, s);
}
static void dense_gate_up_silu2_xq(const BlockQ8_0* Wg, const BlockQ8_0* Wu, const int8_t* xq, const float* dx, float* out, int inter, int cols, cudaStream_t s) {
    if (g_dense_q4) cu::q4_g32_gate_up_silu2_xq(reinterpret_cast<const BlockQ4_G32*>(Wg), reinterpret_cast<const BlockQ4_G32*>(Wu), xq, dx, out, inter, cols, s);
    else cu::q8_0_gate_up_silu2_xq(Wg, Wu, xq, dx, out, inter, cols, s);
}
static void dense_gemv_multi_xq(const cu::Q8Mat* mats, int n, const int8_t* xq, const float* dx, cudaStream_t s) {
    if (g_dense_q4) {
        cu::Q4Mat qm[4];
        for (int i = 0; i < n && i < 4; ++i) {
            qm[i].W = reinterpret_cast<const BlockQ4_G32*>(mats[i].W);
            qm[i].y = mats[i].y;
            qm[i].rows = mats[i].rows;
            qm[i].cols = mats[i].cols;
        }
        cu::q4_g32_gemv_multi_xq(qm, n, xq, dx, s);
    } else {
        cu::q8_0_gemv_multi_xq(mats, n, xq, dx, s);
    }
}
static void dense_gemv_batch_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y,
                                int rows, int cols, int T, cudaStream_t s) {
    if (g_dense_q4) cu::q4_g32_gemv_xq_batch(reinterpret_cast<const BlockQ4_G32*>(W), xq, dx, y, rows, cols, T, s);
    else cu::q8_0_gemv_xq_batch(W, xq, dx, y, rows, cols, T, s);
}
static void dense_gate_up_batch_xq(const BlockQ8_0* Wg, const BlockQ8_0* Wu, const int8_t* xq, const float* dx,
                                   float* out, int inter, int cols, int T, cudaStream_t s) {
    if (g_dense_q4) {
        cu::q4_g32_gate_up_silu2_xq_batch(reinterpret_cast<const BlockQ4_G32*>(Wg),
                                          reinterpret_cast<const BlockQ4_G32*>(Wu), xq, dx, out, inter, cols, T, s);
    } else {
        for (int t = 0; t < T; ++t) {
            cu::q8_0_gate_up_silu2_xq(Wg, Wu, xq + static_cast<size_t>(t) * cols,
                                      dx + static_cast<size_t>(t) * (cols / 32),
                                      out + static_cast<size_t>(t) * inter, inter, cols, s);
        }
    }
}

namespace {

inline float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }

// Short-spin wait for an event that is usually ready within a few microseconds.
// Avoids OS wake-up latency of cudaEventSynchronize on the hot per-layer path.
inline void wait_event_spin(cudaEvent_t evt) {
    for (int i = 0;; ++i) {
        cudaError_t r = cudaEventQuery(evt);
        if (r != cudaErrorNotReady) break;
#ifdef __AVX2__
        if (i < 4000) { _mm_pause(); continue; }
#endif
        std::this_thread::yield();
    }
}

// Quantize a float vector to per-32-block int8 (same format as the GPU xq path).
// xsum[b] is the plain sum of the block's int8 values, for the -8 weight offset.
inline void cpu_quantize_q8(const float* x, int n, int8_t* xq, float* xs, int* xsum) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float scale = amax / 127.0f;
        const float inv = scale > 0.0f ? (1.0f / scale) : 0.0f;
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::lrintf(xb[i] * inv));
            v = std::max(-127, std::min(127, v));
            xq[b * 32 + i] = static_cast<int8_t>(v);
            sum += v;
        }
        xs[b] = scale;
        xsum[b] = sum;
    }
}

// Q4_G32 weights x int8 activation block dot on CPU (unsigned*unsigned via maddubs).
// Weight nibble q in [0,15] means (q-8); the -8 offset is removed with xsum.
inline float q4_g32_dot_q8_cpu(const BlockQ4_G32* blk, const int8_t* xq, float xscale, int xsum) {
    int dot = 0;
#ifdef __AVX2__
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->qs));
    __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(b, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
    __m128i w0 = _mm_unpacklo_epi8(lo, hi); // elements 0..15
    __m128i w1 = _mm_unpackhi_epi8(lo, hi); // elements 16..31
    __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq));
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq + 16));
    __m128i p0 = _mm_maddubs_epi16(w0, x0);
    __m128i p1 = _mm_maddubs_epi16(w1, x1);
    __m256i pp = _mm256_set_m128i(p1, p0);
    __m256i t = _mm256_madd_epi16(pp, _mm256_set1_epi16(1));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    dot = _mm_cvtsi128_si32(s);
#else
    for (int i = 0; i < 16; ++i) {
        uint8_t bb = blk->qs[i];
        dot += static_cast<int>(bb & 0x0F) * static_cast<int>(xq[2 * i]);
        dot += static_cast<int>(bb >> 4) * static_cast<int>(xq[2 * i + 1]);
    }
#endif
    dot -= 8 * xsum;
    return static_cast<float>(dot) * fp16_to_f32(blk->d) * xscale;
}

// One full MoE expert on CPU: gate/up -> silu*up -> down, accumulated with weight.
void cpu_expert_forward(const uint8_t* expert, const float* x, float* out, float weight) {
    const BlockQ4_G32* w_gu = reinterpret_cast<const BlockQ4_G32*>(expert);
    const BlockQ4_G32* w_dn = reinterpret_cast<const BlockQ4_G32*>(expert + kQ4GateUpBytes);
    constexpr int kNbIn = kHiddenSize / 32;
    constexpr int kNbMid = kMoeIntermediate / 32;
    int8_t xq[kHiddenSize];
    float xs[kNbIn];
    int xsum[kNbIn];
    cpu_quantize_q8(x, kHiddenSize, xq, xs, xsum);

    float inter[kMoeIntermediate];
    for (int r = 0; r < kMoeIntermediate; ++r) {
        const BlockQ4_G32* g = w_gu + static_cast<size_t>(r) * kNbIn;
        const BlockQ4_G32* u = w_gu + static_cast<size_t>(r + kMoeIntermediate) * kNbIn;
        float ga = 0.0f, ua = 0.0f;
        for (int b = 0; b < kNbIn; ++b) {
            ga += q4_g32_dot_q8_cpu(&g[b], xq + b * 32, xs[b], xsum[b]);
            ua += q4_g32_dot_q8_cpu(&u[b], xq + b * 32, xs[b], xsum[b]);
        }
        inter[r] = cpu_silu(ga) * ua;
    }

    int8_t mq[kMoeIntermediate];
    float ms[kNbMid];
    int msum[kNbMid];
    cpu_quantize_q8(inter, kMoeIntermediate, mq, ms, msum);
    for (int r = 0; r < kHiddenSize; ++r) {
        const BlockQ4_G32* dn = w_dn + static_cast<size_t>(r) * kNbMid;
        float acc = 0.0f;
        for (int b = 0; b < kNbMid; ++b) {
            acc += q4_g32_dot_q8_cpu(&dn[b], mq + b * 32, ms[b], msum[b]);
        }
        out[r] += acc * weight;
    }
}

} // namespace

AgnesEngine::~AgnesEngine() {
    shutdown();
}

void AgnesEngine::start_ple_worker() {
    if (ple_thread_.joinable()) return;
    ple_stop_ = false;
    ple_busy_ = false;
    ple_thread_ = std::thread([this]() {
        for (;;) {
            int p2 = 0, p1 = 0, curr = 0;
            {
                std::unique_lock<std::mutex> lk(ple_mu_);
                ple_cv_.wait(lk, [this] { return ple_stop_ || ple_busy_; });
                if (ple_stop_ && !ple_busy_) return;
                p2 = ple_p2_; p1 = ple_p1_; curr = ple_curr_;
            }
            ngram_.lookup_token(p2, p1, curr, h_ple_buf_);
            {
                std::lock_guard<std::mutex> lk(ple_mu_);
                ple_busy_ = false;
            }
            ple_done_cv_.notify_one();
        }
    });
}

void AgnesEngine::stop_ple_worker() {
    if (!ple_thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        ple_stop_ = true;
    }
    ple_cv_.notify_all();
    ple_thread_.join();
    ple_stop_ = false;
    ple_busy_ = false;
}

void AgnesEngine::dispatch_ple_lookup(int prev2_id, int prev1_id, int curr_id) {
    if (!ple_thread_.joinable()) start_ple_worker();
    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        ple_p2_ = prev2_id;
        ple_p1_ = prev1_id;
        ple_curr_ = curr_id;
        ple_busy_ = true;
    }
    ple_cv_.notify_one();
}

void AgnesEngine::wait_ple_lookup() {
    std::unique_lock<std::mutex> lk(ple_mu_);
    ple_done_cv_.wait(lk, [this] { return !ple_busy_; });
}

void AgnesEngine::build_mtp_weight_cache() {
    const std::string pfx = "mtp.layers.0.";
    mtp_w_.pre_fc_norm_embed = tf32("mtp.pre_fc_norm_embedding.weight", true);
    mtp_w_.pre_fc_norm_hidden = tf32("mtp.pre_fc_norm_hidden.weight", true);
    mtp_w_.mix_hc_norm = tf32("mtp.hyper_connection_mixer.hc_norm.weight", true);
    mtp_w_.mix_hc_down = tq8("mtp.hyper_connection_mixer.input_mix_weight_down.weight", true);
    mtp_w_.mix_hc_up = tq8("mtp.hyper_connection_mixer.input_mix_weight_up.weight", true);
    mtp_w_.fc_embed = tq8("mtp.fc_embedding.weight", true);
    mtp_w_.fc_hidden = tq8("mtp.fc_hidden.weight", true);
    mtp_w_.attn_hc_norm = tf32(pfx + "attn_hyper_connection.hc_norm.weight", true);
    mtp_w_.attn_hc_down = tq8(pfx + "attn_hyper_connection.input_mix_weight_down.weight", true);
    mtp_w_.attn_hc_up = tq8(pfx + "attn_hyper_connection.input_mix_weight_up.weight", true);
    mtp_w_.attn_hc_inject = tf32(pfx + "attn_hyper_connection.block_inject_weight.weight", true);
    mtp_w_.q_proj = tq8(pfx + "self_attn.q_proj.weight", true);
    mtp_w_.k_proj = tq8(pfx + "self_attn.k_proj.weight", true);
    mtp_w_.v_proj = tq8(pfx + "self_attn.v_proj.weight", true);
    mtp_w_.q_norm = tf32(pfx + "self_attn.q_norm.weight", true);
    mtp_w_.k_norm = tf32(pfx + "self_attn.k_norm.weight", true);
    mtp_w_.o_proj = tq8(pfx + "self_attn.o_proj.weight", true);
    mtp_w_.mlp_hc_norm = tf32(pfx + "mlp_hyper_connection.hc_norm.weight", true);
    mtp_w_.mlp_hc_down = tq8(pfx + "mlp_hyper_connection.input_mix_weight_down.weight", true);
    mtp_w_.mlp_hc_up = tq8(pfx + "mlp_hyper_connection.input_mix_weight_up.weight", true);
    mtp_w_.mlp_hc_inject = tf32(pfx + "mlp_hyper_connection.block_inject_weight.weight", true);
    mtp_w_.router = tf32(pfx + "mlp.gate.weight", true);
    mtp_w_.sh_gate = tq8(pfx + "mlp.shared_expert.gate_proj.weight", true);
    mtp_w_.sh_up = tq8(pfx + "mlp.shared_expert.up_proj.weight", true);
    mtp_w_.sh_down = tq8(pfx + "mlp.shared_expert.down_proj.weight", true);
    mtp_w_.sh_sg = tf32(pfx + "mlp.shared_expert_gate.weight", true);
}

void AgnesEngine::shutdown() {
    ready_.store(false);
    stop_ple_worker();
    if (compute_stream_) { cudaStreamSynchronize(compute_stream_); cudaStreamDestroy(compute_stream_); compute_stream_ = nullptr; }
    if (copy_stream_) { cudaStreamSynchronize(copy_stream_); cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }

    for (int i = 0; i < kStagingSlots; ++i) {
        if (staging_ready_[i]) { cudaEventDestroy(staging_ready_[i]); staging_ready_[i] = nullptr; }
        if (staging_free_[i]) { cudaEventDestroy(staging_free_[i]); staging_free_[i] = nullptr; }
        if (staging_upload_done_[i]) { cudaEventDestroy(staging_upload_done_[i]); staging_upload_done_[i] = nullptr; }
    }
    ssd_pending_.clear();
    ssd_reader_.close();
    for (auto* gv : {&g_attn_front_, &g_mlp_front_, &g_shared_, &g_delta_}) {
        for (auto& g : *gv) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } }
        gv->clear();
    }
    if (cap_stream_) { cudaStreamDestroy(cap_stream_); cap_stream_ = nullptr; }
    if (topk_evt_) { cudaEventDestroy(topk_evt_); topk_evt_ = nullptr; }
    if (sample_evt_) { cudaEventDestroy(sample_evt_); sample_evt_ = nullptr; }
    for (int l = 0; l < kNumLogicalLayers; ++l) {
        for (int k = 0; k < 7; ++k) {
            if (trace_ev_[l][k]) { cudaEventDestroy(trace_ev_[l][k]); trace_ev_[l][k] = nullptr; }
        }
    }
    for (auto& e : vram_ready_evt_) {
        if (e) { cudaEventDestroy(e); e = nullptr; }
    }
    vram_ready_evt_.clear();
    vram_pending_.clear();
    if (rebalance_evt_) { cudaEventDestroy(rebalance_evt_); rebalance_evt_ = nullptr; }
    if (cpu_upload_evt_) { cudaEventDestroy(cpu_upload_evt_); cpu_upload_evt_ = nullptr; }
    if (wait_evt_a_) { cudaEventDestroy(wait_evt_a_); wait_evt_a_ = nullptr; }
    if (wait_evt_b_) { cudaEventDestroy(wait_evt_b_); wait_evt_b_ = nullptr; }
    if (d_dense_blob_) { cudaFree(d_dense_blob_); d_dense_blob_ = nullptr; }
    if (d_mtp_blob_) { cudaFree(d_mtp_blob_); d_mtp_blob_ = nullptr; }
    if (d_expert_pool_) { cudaFree(d_expert_pool_); d_expert_pool_ = nullptr; }
    if (d_staging_pool_) { cudaFree(d_staging_pool_); d_staging_pool_ = nullptr; }

    for (auto& st : states_) {
        if (st.d_delta_state) cudaFree(st.d_delta_state);
        if (st.d_conv_state) cudaFree(st.d_conv_state);
        if (st.d_k_cache) cudaFree(st.d_k_cache);
        if (st.d_v_cache) cudaFree(st.d_v_cache);
        if (st.d_ind_tail_k) cudaFree(st.d_ind_tail_k);
        if (st.d_ind_tail_pos) cudaFree(st.d_ind_tail_pos);
        if (st.d_ind_comp_k) cudaFree(st.d_ind_comp_k);
        if (st.d_ind_scores) cudaFree(st.d_ind_scores);
        if (st.d_ind_topk) cudaFree(st.d_ind_topk);
        if (st.d_ind_nsel) cudaFree(st.d_ind_nsel);
    }
    states_.clear();

    if (d_mtp_k_cache_) { cudaFree(d_mtp_k_cache_); d_mtp_k_cache_ = nullptr; }
    if (d_mtp_v_cache_) { cudaFree(d_mtp_v_cache_); d_mtp_v_cache_ = nullptr; }
    if (d_mtp_ind_tail_k_) { cudaFree(d_mtp_ind_tail_k_); d_mtp_ind_tail_k_ = nullptr; }
    if (d_mtp_ind_tail_pos_) { cudaFree(d_mtp_ind_tail_pos_); d_mtp_ind_tail_pos_ = nullptr; }
    if (d_mtp_ind_comp_k_) { cudaFree(d_mtp_ind_comp_k_); d_mtp_ind_comp_k_ = nullptr; }
    if (d_mtp_ind_scores_) { cudaFree(d_mtp_ind_scores_); d_mtp_ind_scores_ = nullptr; }
    if (d_mtp_ind_topk_) { cudaFree(d_mtp_ind_topk_); d_mtp_ind_topk_ = nullptr; }
    if (d_mtp_ind_nsel_) { cudaFree(d_mtp_ind_nsel_); d_mtp_ind_nsel_ = nullptr; }
    if (d_ple_conv_state_) { cudaFree(d_ple_conv_state_); d_ple_conv_state_ = nullptr; }

    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_ple_in_); freep(d_h_); freep(d_h_norm_); freep(d_hc_down_); freep(d_hc_up_); freep(d_hc_inj_);
    freep(d_x_); freep(d_block_out_); freep(d_qkv_); freep(d_conv_out_); freep(d_z_); freep(d_a_); freep(d_b_);
    freep(d_attn_q_); freep(d_attn_k_); freep(d_attn_v_); freep(d_attn_out_); freep(d_attn_scratch_); freep(d_ind_qk_);
    freep(d_moe_out_); freep(d_sh_gate_); freep(d_sh_up_); freep(d_sh_out_); freep(d_sh_sg_);
    freep(d_exp_inter_); freep(d_expert_inter8_); freep(d_router_logits_); freep(d_topk_idx_); freep(d_topk_w_);
    freep(d_logits_); freep(d_argmax_); freep(d_sample_v_); freep(d_sample_i_);
    freep(d_ple_k_); freep(d_ple_kn_); freep(d_ple_qn_); freep(d_ple_v_); freep(d_ple_gv_); freep(d_ple_gvn_);
    freep(d_mtp_h_); freep(d_mtp_e_); freep(d_mtp_x_); freep(d_mtp_mix_);
    freep(d_cpu_out_);
    freep(d_xq_); freep(d_xdq_); freep(d_pos_args_);
    // Free batched prompt buffers
    for (float** p : {&b_h_, &b_h_norm_, &b_hc_down_, &b_hc_up_, &b_hc_inj_, &b_x_, &b_x_mlp_, &b_hc_down_mlp_, &b_hc_inj_mlp_,
                      &b_qkv_, &b_z_, &b_a_, &b_b_, &b_conv_, &b_attn_out_, &b_block_out_, &b_attn_q_, &b_attn_k_, &b_attn_v_,
                      &b_attn_norm_, &b_gate_, &b_router_logits_, &b_moe_out_, &b_sh_gate_, &b_sh_sg_, &b_ple_in_, &b_ple_k_, &b_ple_v_,
                      &b_ple_kn_, &b_ple_qn_, &b_ple_gv_, &b_ple_gvn_, &b_ple_out_, &b_topk_w_, &b_dx_, &b_dx2_, &b_int_dx_,
                      &b_exp_inter_, &b_assign_w_, &b_cpu_out_}) {
        if (*p) { cudaFree(*p); *p = nullptr; }
    }
    for (int** p : {&b_topk_idx_, &b_csr_off_, &b_assign_tok_}) {
        if (*p) { cudaFree(*p); *p = nullptr; }
    }
    if (b_xq_) { cudaFree(b_xq_); b_xq_ = nullptr; }
    if (b_int_xq_) { cudaFree(b_int_xq_); b_int_xq_ = nullptr; }
    if (b_exp_ptrs_) { cudaFree(b_exp_ptrs_); b_exp_ptrs_ = nullptr; }
    if (b_h_topk_idx_) { cudaFreeHost(b_h_topk_idx_); b_h_topk_idx_ = nullptr; }
    if (b_h_topk_w_) { cudaFreeHost(b_h_topk_w_); b_h_topk_w_ = nullptr; }
    if (b_h_x_) { cudaFreeHost(b_h_x_); b_h_x_ = nullptr; }
    if (b_h_moe_) { cudaFreeHost(b_h_moe_); b_h_moe_ = nullptr; }
    if (b_h_cpu_out_) { cudaFreeHost(b_h_cpu_out_); b_h_cpu_out_ = nullptr; }
    if (d_grammar_mask_) { cudaFree(d_grammar_mask_); d_grammar_mask_ = nullptr; }
    if (b_h_exp_ptrs_) { cudaFreeHost(b_h_exp_ptrs_); b_h_exp_ptrs_ = nullptr; }
    if (b_h_csr_off_) { cudaFreeHost(b_h_csr_off_); b_h_csr_off_ = nullptr; }
    if (b_h_assign_tok_) { cudaFreeHost(b_h_assign_tok_); b_h_assign_tok_ = nullptr; }
    if (b_h_assign_w_) { cudaFreeHost(b_h_assign_w_); b_h_assign_w_ = nullptr; }
    batch_init_ = false;
    if (h_pos_args_) { cudaFreeHost(h_pos_args_); h_pos_args_ = nullptr; }
    if (h_ple_buf_) { cudaFreeHost(h_ple_buf_); h_ple_buf_ = nullptr; }
    if (h_embed_tmp_) { cudaFreeHost(h_embed_tmp_); h_embed_tmp_ = nullptr; }
    if (h_cpu_x_) { cudaFreeHost(h_cpu_x_); h_cpu_x_ = nullptr; }
    if (h_cpu_out_) { cudaFreeHost(h_cpu_out_); h_cpu_out_ = nullptr; }
    if (h_topk_idx_) { cudaFreeHost(h_topk_idx_); h_topk_idx_ = nullptr; }
    if (h_sample_) { cudaFreeHost(h_sample_); h_sample_ = nullptr; }
    if (h_topk_w_) { cudaFreeHost(h_topk_w_); h_topk_w_ = nullptr; }
    freep(d_pen_ids_); freep(d_pen_counts_); freep(d_pen_dry_);
    if (h_pen_ids_) { cudaFreeHost(h_pen_ids_); h_pen_ids_ = nullptr; }
    if (h_pen_counts_) { cudaFreeHost(h_pen_counts_); h_pen_counts_ = nullptr; }
    if (h_pen_dry_) { cudaFreeHost(h_pen_dry_); h_pen_dry_ = nullptr; }

    for (auto& c : pinned_chunks_) cudaHostUnregister(c.first);
    pinned_chunks_.clear();
    h_experts_pinned_ = false;
    if (h_experts_ram_) {
        std::free(h_experts_ram_);
        h_experts_ram_ = nullptr;
    }
    if (experts_fd_ >= 0) { ::close(experts_fd_); experts_fd_ = -1; }
    ngram_.close();
}

const BlockQ8_0* AgnesEngine::tq8(const std::string& name, bool mtp) const {
    const auto& map = mtp ? mtp_tensors_ : dense_tensors_;
    auto it = map.find(name);
    if (it == map.end()) {
        std::fprintf(stderr, "FATAL: missing Q8_0 tensor %s\n", name.c_str());
        std::abort();
    }
    return reinterpret_cast<const BlockQ8_0*>(it->second.ptr);
}

const float* AgnesEngine::tf32(const std::string& name, bool mtp) const {
    const auto& map = mtp ? mtp_tensors_ : dense_tensors_;
    auto it = map.find(name);
    if (it == map.end()) {
        std::fprintf(stderr, "FATAL: missing F32 tensor %s\n", name.c_str());
        std::abort();
    }
    return reinterpret_cast<const float*>(it->second.ptr);
}

void AgnesEngine::build_layer_weight_cache() {
    lw_.assign(kNumPhysicalLayers, LayerWeights{});
    for (int phys = 0; phys < kNumPhysicalLayers; ++phys) {
        LayerWeights w;
        std::string p = "layers." + std::to_string(phys) + ".";
        w.attn_hc_norm = tf32(p + "attn_hyper_connection.hc_norm.weight");
        w.attn_hc_down = tq8(p + "attn_hyper_connection.input_mix_weight_down.weight");
        w.attn_hc_up = tq8(p + "attn_hyper_connection.input_mix_weight_up.weight");
        w.attn_hc_inject = tf32(p + "attn_hyper_connection.block_inject_weight.weight");
        w.mlp_hc_norm = tf32(p + "mlp_hyper_connection.hc_norm.weight");
        w.mlp_hc_down = tq8(p + "mlp_hyper_connection.input_mix_weight_down.weight");
        w.mlp_hc_up = tq8(p + "mlp_hyper_connection.input_mix_weight_up.weight");
        w.mlp_hc_inject = tf32(p + "mlp_hyper_connection.block_inject_weight.weight");
        w.router = tf32(p + "mlp.gate.weight");
        w.sh_gate = tq8(p + "mlp.shared_expert.gate_proj.weight");
        w.sh_up = tq8(p + "mlp.shared_expert.up_proj.weight");
        w.sh_down = tq8(p + "mlp.shared_expert.down_proj.weight");
        w.sh_gate_w = tf32(p + "mlp.shared_expert_gate.weight");
        if (!physical_is_sparse_attn(phys)) {
            w.lin_qkv = tq8(p + "linear_attn.in_proj_qkv.weight");
            w.lin_z = tq8(p + "linear_attn.in_proj_z.weight");
            w.lin_a = tf32(p + "linear_attn.in_proj_a.weight");
            w.lin_b = tf32(p + "linear_attn.in_proj_b.weight");
            w.lin_conv_w = tf32(p + "linear_attn.conv1d.weight");
            w.lin_A_log = tf32(p + "linear_attn.A_log");
            w.lin_dt_bias = tf32(p + "linear_attn.dt_bias");
            w.lin_norm = tf32(p + "linear_attn.norm.weight");
            w.lin_out = tq8(p + "linear_attn.out_proj.weight");
        } else {
            w.q_proj = tq8(p + "self_attn.q_proj.weight");
            w.k_proj = tq8(p + "self_attn.k_proj.weight");
            w.v_proj = tq8(p + "self_attn.v_proj.weight");
            w.o_proj = tq8(p + "self_attn.o_proj.weight");
            w.q_norm = tf32(p + "self_attn.q_norm.weight");
            w.k_norm = tf32(p + "self_attn.k_norm.weight");
            w.ind_qk = tq8(p + "self_attn.indexer.index_qk_proj.weight");
            w.ind_q_norm = tf32(p + "self_attn.indexer.q_layernorm.weight");
            w.ind_k_norm = tf32(p + "self_attn.indexer.k_layernorm.weight");
        }
        if (phys == 1) {
            w.ple_key = tq8(p + "ple.key_proj.weight");
            w.ple_value = tq8(p + "ple.value_proj.weight");
            w.ple_norm_key = tf32(p + "ple.norm_key.weight");
            w.ple_norm_query = tf32(p + "ple.norm_query.weight");
            w.ple_norm_conv = tf32(p + "ple.norm_conv.weight");
            w.ple_conv_w = tf32(p + "ple.conv1d.weight");
        }
        lw_[phys] = w;
    }
    final_hc_norm_ = tf32("model.language_model.hyper_connection_mixer.hc_norm.weight");
    final_hc_down_ = tq8("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    final_hc_up_ = tq8("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    lm_head_ = tq8("lm_head.weight");
}

bool AgnesEngine::load_dense_blob(const std::string& path, bool is_mtp, std::string* err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "failed to open " + path;
        return false;
    }
    PackBlobHeader hdr{};
    if (!SafetensorsIndex::pread_fd(fd, 0, &hdr, sizeof(hdr)) || hdr.magic != kPackMagicDense) {
        ::close(fd);
        if (err) *err = "invalid blob magic: " + path;
        return false;
    }
    std::vector<PackTensorEntry> entries(hdr.num_entries);
    if (!SafetensorsIndex::pread_fd(fd, sizeof(hdr), entries.data(), entries.size() * sizeof(PackTensorEntry))) {
        ::close(fd);
        if (err) *err = "failed reading entries: " + path;
        return false;
    }

    // Separate CPU-only embed_tokens from GPU weights to save ~540 MB VRAM.
    // Default packs dense matrices to Q4_G32 for memory/bandwidth; set AGNES_DENSE_Q8=1 to keep Q8_0.
    if (!is_mtp) {
        const char* v = std::getenv("AGNES_DENSE_Q8");
        g_dense_q4 = !(v && v[0] && v[0] != '0');
    }
    auto convert_to_q4 = [&](const PackTensorEntry& e) -> bool {
        return !is_mtp && g_dense_q4 && e.dtype == static_cast<uint32_t>(PackDtype::Q8_0) &&
               std::string(e.name) != "lm_head.weight";
    };
    auto out_nbytes = [&](const PackTensorEntry& e) -> uint64_t {
        if (convert_to_q4(e)) return (e.nbytes / sizeof(BlockQ8_0)) * sizeof(BlockQ4_G32);
        return e.nbytes;
    };
    uint64_t gpu_bytes = 0;
    for (const auto& e : entries) {
        if (!is_mtp && std::string(e.name) == "model.language_model.embed_tokens.weight") {
            cpu_embed_tokens_.resize(e.nbytes / sizeof(BlockQ8_0));
            if (!SafetensorsIndex::pread_fd(fd, hdr.data_offset + e.offset, cpu_embed_tokens_.data(), e.nbytes)) {
                ::close(fd);
                if (err) *err = "failed reading embed_tokens";
                return false;
            }
            continue;
        }
        uint64_t aligned = (out_nbytes(e) + 255ULL) & ~255ULL;
        gpu_bytes += aligned;
    }

    uint8_t* d_blob = nullptr;
    cu::check_cuda(cudaMalloc(&d_blob, gpu_bytes), is_mtp ? "cudaMalloc mtp_blob" : "cudaMalloc dense_blob");
    if (is_mtp) d_mtp_blob_ = d_blob;
    else { d_dense_blob_ = d_blob; dense_gpu_bytes_ = gpu_bytes; }

    std::vector<uint8_t> tmp;
    std::vector<uint8_t> tmp4;
    uint64_t cursor = 0;
    auto& out_map = is_mtp ? mtp_tensors_ : dense_tensors_;
    for (const auto& e : entries) {
        if (!is_mtp && std::string(e.name) == "model.language_model.embed_tokens.weight") continue;
        tmp.resize(e.nbytes);
        if (!SafetensorsIndex::pread_fd(fd, hdr.data_offset + e.offset, tmp.data(), e.nbytes)) {
            ::close(fd);
            if (err) *err = std::string("failed reading tensor ") + e.name;
            return false;
        }
        uint64_t nb = out_nbytes(e);
        const void* src_ptr = tmp.data();
        PackDtype dt = static_cast<PackDtype>(e.dtype);
        if (convert_to_q4(e)) {
            size_t nblk = e.nbytes / sizeof(BlockQ8_0);
            tmp4.resize(nb);
            const BlockQ8_0* src = reinterpret_cast<const BlockQ8_0*>(tmp.data());
            BlockQ4_G32* dst = reinterpret_cast<BlockQ4_G32*>(tmp4.data());
            for (size_t b = 0; b < nblk; ++b) {
                float vals[32];
                float d = fp16_to_f32(src[b].d);
                for (int i = 0; i < 32; ++i) vals[i] = d * static_cast<float>(src[b].qs[i]);
                quantize_block_q4_g32(vals, dst[b], true);
            }
            src_ptr = tmp4.data();
            dt = PackDtype::Q4_G32;
        }
        cu::check_cuda(cudaMemcpy(d_blob + cursor, src_ptr, nb, cudaMemcpyHostToDevice), "copy dense tensor");
        out_map[e.name] = GpuTensor{d_blob + cursor, dt, nb};
        cursor += (nb + 255ULL) & ~255ULL;
    }
    ::close(fd);
    std::printf("  Loaded %s -> %.1f MiB GPU VRAM (%zu tensors)\n",
                path.c_str(), gpu_bytes / (1024.0 * 1024.0), out_map.size());
    return true;
}

bool AgnesEngine::init_kv_and_states(std::string* err) {
    (void)err;
    int max_ctx = cfg_.max_ctx;
    int max_groups = (max_ctx + kIndexerCompressRatio - 1) / kIndexerCompressRatio;
    states_.resize(kNumLogicalLayers);
    kv_state_bytes_ = 0;

    for (int l = 0; l < kNumLogicalLayers; ++l) {
        auto& st = states_[l];
        if (!is_sparse_attn_layer(l)) {
            size_t s_bytes = static_cast<size_t>(kLinearNumVHeads) * kLinearHeadKDim * kLinearHeadVDim * sizeof(float);
            size_t c_bytes = static_cast<size_t>(kLinearConvDim) * (kLinearConvKernel - 1) * sizeof(float);
            cu::check_cuda(cudaMalloc(&st.d_delta_state, s_bytes), "alloc delta_state");
            cu::check_cuda(cudaMalloc(&st.d_conv_state, c_bytes), "alloc conv_state");
            kv_state_bytes_ += s_bytes + c_bytes;
        } else {
            size_t kv_bytes = static_cast<size_t>(max_ctx) * kAttnKVDim * sizeof(__half);
            cu::check_cuda(cudaMalloc(&st.d_k_cache, kv_bytes), "alloc k_cache");
            cu::check_cuda(cudaMalloc(&st.d_v_cache, kv_bytes), "alloc v_cache");
            cu::check_cuda(cudaMalloc(&st.d_ind_tail_k, kIndexerCompressRatio * kIndexerHeadDim * sizeof(float)), "alloc ind_tail_k");
            cu::check_cuda(cudaMalloc(&st.d_ind_tail_pos, kIndexerCompressRatio * 3 * sizeof(int)), "alloc ind_tail_pos");
            cu::check_cuda(cudaMalloc(&st.d_ind_comp_k, max_groups * kIndexerHeadDim * sizeof(float)), "alloc ind_comp_k");
            cu::check_cuda(cudaMalloc(&st.d_ind_scores, max_groups * sizeof(float)), "alloc ind_scores");
            cu::check_cuda(cudaMalloc(&st.d_ind_topk, (kIndexerBudget / kIndexerCompressRatio) * sizeof(int)), "alloc ind_topk");
            cu::check_cuda(cudaMalloc(&st.d_ind_nsel, sizeof(int)), "alloc ind_nsel");
            kv_state_bytes_ += 2 * kv_bytes + max_groups * (kIndexerHeadDim + 1) * sizeof(float);
        }
    }

    if (has_mtp_) {
        size_t kv_bytes = static_cast<size_t>(max_ctx) * kAttnKVDim * sizeof(__half);
        cu::check_cuda(cudaMalloc(&d_mtp_k_cache_, kv_bytes), "alloc mtp k");
        cu::check_cuda(cudaMalloc(&d_mtp_v_cache_, kv_bytes), "alloc mtp v");
        cu::check_cuda(cudaMalloc(&d_mtp_ind_tail_k_, kIndexerCompressRatio * kIndexerHeadDim * sizeof(float)), "alloc mtp tail");
        cu::check_cuda(cudaMalloc(&d_mtp_ind_tail_pos_, kIndexerCompressRatio * 3 * sizeof(int)), "alloc mtp tail pos");
        cu::check_cuda(cudaMalloc(&d_mtp_ind_comp_k_, max_groups * kIndexerHeadDim * sizeof(float)), "alloc mtp comp");
        cu::check_cuda(cudaMalloc(&d_mtp_ind_scores_, max_groups * sizeof(float)), "alloc mtp sc");
        cu::check_cuda(cudaMalloc(&d_mtp_ind_topk_, (kIndexerBudget / kIndexerCompressRatio) * sizeof(int)), "alloc mtp topk");
        cu::check_cuda(cudaMalloc(&d_mtp_ind_nsel_, sizeof(int)), "alloc mtp nsel");
        kv_state_bytes_ += 2 * kv_bytes;
    }

    cu::check_cuda(cudaMalloc(&d_ple_conv_state_, static_cast<size_t>(kHcHiddenSize) * kPleConvStateLen * sizeof(float)), "alloc ple_conv");
    kv_state_bytes_ += static_cast<size_t>(kHcHiddenSize) * kPleConvStateLen * sizeof(float);

    // Scratch buffers
    auto alloc_f = [](float*& p, size_t n) { cu::check_cuda(cudaMalloc(&p, n * sizeof(float)), "alloc scratch"); };
    alloc_f(d_ple_in_, kPleEmbedDim);
    alloc_f(d_h_, kHcHiddenSize);
    alloc_f(d_h_norm_, kHcHiddenSize);
    alloc_f(d_hc_down_, kHcLowRank);
    alloc_f(d_hc_up_, kHcHiddenSize);
    alloc_f(d_hc_inj_, kHcCount);
    alloc_f(d_x_, kHiddenSize);
    alloc_f(d_block_out_, kHiddenSize);
    alloc_f(d_qkv_, kLinearConvDim);
    alloc_f(d_conv_out_, kLinearConvDim);
    alloc_f(d_z_, kLinearValDim);
    alloc_f(d_a_, kLinearNumVHeads);
    alloc_f(d_b_, kLinearNumVHeads);
    alloc_f(d_attn_q_, kAttnQDim * 2);
    alloc_f(d_attn_k_, kAttnKVDim);
    alloc_f(d_attn_v_, kAttnKVDim);
    alloc_f(d_attn_out_, kAttnQDim);
    alloc_f(d_attn_scratch_, static_cast<size_t>(kAttnNumQHeads) * kAttnSplits * (2 + kAttnHeadDim));
    alloc_f(d_ind_qk_, (kIndexerNHeads + kIndexerKVHeads) * kIndexerHeadDim);
    alloc_f(d_moe_out_, kHiddenSize);
    alloc_f(d_sh_gate_, kSharedIntermediate);
    alloc_f(d_sh_up_, kSharedIntermediate);
    alloc_f(d_sh_out_, kHiddenSize);
    alloc_f(d_sh_sg_, 1);
    alloc_f(d_exp_inter_, kMoeIntermediate);
    alloc_f(d_expert_inter8_, 8 * kMoeIntermediate);
    alloc_f(d_router_logits_, kNumExperts);
    cu::check_cuda(cudaMalloc(&d_topk_idx_, kNumExpertsPerTok * sizeof(int)), "alloc topk_idx");
    alloc_f(d_topk_w_, kNumExpertsPerTok);
    alloc_f(d_logits_, kVocabSize);
    cu::check_cuda(cudaMalloc(&d_argmax_, sizeof(int)), "alloc argmax");
    cu::check_cuda(cudaMalloc(&d_sample_v_, static_cast<size_t>(64 * 32) * sizeof(float)), "alloc sample cands");
    cu::check_cuda(cudaMalloc(&d_sample_i_, static_cast<size_t>(64 * 32) * sizeof(int)), "alloc sample cands idx");
    alloc_f(d_ple_k_, kHcHiddenSize);
    alloc_f(d_ple_kn_, kHcHiddenSize);
    alloc_f(d_ple_qn_, kHcHiddenSize);
    alloc_f(d_ple_v_, kHiddenSize);
    alloc_f(d_ple_gv_, kHcHiddenSize);
    alloc_f(d_ple_gvn_, kHcHiddenSize);
    alloc_f(d_mtp_h_, kHcHiddenSize);
    alloc_f(d_mtp_e_, kHiddenSize);
    alloc_f(d_mtp_x_, kHiddenSize);
    alloc_f(d_mtp_mix_, kHiddenSize);

    alloc_f(d_cpu_out_, kHiddenSize);
    cu::check_cuda(cudaMalloc(&d_xq_, 8192), "alloc xq");
    alloc_f(d_xdq_, 256);
    cu::check_cuda(cudaMalloc(&d_pos_args_, 4 * sizeof(int)), "alloc pos args");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pos_args_), 4 * sizeof(int), cudaHostAllocDefault), "alloc pinned pos args");
    h_logits_.resize(kVocabSize);
    // Pinned host buffers: avoid pageable async-copy stalls on the hot path.
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_ple_buf_), kPleEmbedDim * sizeof(float), cudaHostAllocDefault), "alloc pinned ple");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_embed_tmp_), kHiddenSize * sizeof(float), cudaHostAllocDefault), "alloc pinned embed");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_cpu_x_), kHiddenSize * sizeof(float), cudaHostAllocDefault), "alloc pinned cpu x");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_cpu_out_), kHiddenSize * sizeof(float), cudaHostAllocDefault), "alloc pinned cpu out");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_topk_idx_), kNumExpertsPerTok * sizeof(int), cudaHostAllocDefault), "alloc pinned topk idx");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_sample_), sizeof(int), cudaHostAllocDefault), "alloc pinned sample");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_topk_w_), kNumExpertsPerTok * sizeof(float), cudaHostAllocDefault), "alloc pinned topk w");
    cu::check_cuda(cudaMalloc(&d_pen_ids_, kMaxPenaltyEntries * sizeof(int)), "alloc pen ids");
    cu::check_cuda(cudaMalloc(&d_pen_counts_, kMaxPenaltyEntries * sizeof(int)), "alloc pen counts");
    cu::check_cuda(cudaMalloc(&d_pen_dry_, kMaxPenaltyEntries * sizeof(float)), "alloc pen dry");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pen_ids_), kMaxPenaltyEntries * sizeof(int), cudaHostAllocDefault), "alloc pinned pen ids");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pen_counts_), kMaxPenaltyEntries * sizeof(int), cudaHostAllocDefault), "alloc pinned pen counts");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pen_dry_), kMaxPenaltyEntries * sizeof(float), cudaHostAllocDefault), "alloc pinned pen dry");

    reset_conversation_state();
    std::printf("  Allocated KV/recurrent state (max_ctx=%d): %.1f MiB VRAM\n",
                max_ctx, kv_state_bytes_ / (1024.0 * 1024.0));
    return true;
}

void AgnesEngine::snapshot_state(std::vector<uint8_t>& out) const {
    out.clear();
    auto append = [&](const void* d_ptr, size_t bytes) {
        size_t off = out.size();
        out.resize(off + bytes);
        cudaMemcpy(out.data() + off, d_ptr, bytes, cudaMemcpyDeviceToHost);
    };
    int max_groups = (cfg_.max_ctx + kIndexerCompressRatio - 1) / kIndexerCompressRatio;
    size_t kv_bytes = static_cast<size_t>(cfg_.max_ctx) * kAttnKVDim * sizeof(__half);
    size_t delta_bytes = static_cast<size_t>(kLinearNumVHeads) * kLinearHeadKDim * kLinearHeadVDim * sizeof(float);
    size_t conv_bytes = static_cast<size_t>(kLinearConvDim) * (kLinearConvKernel - 1) * sizeof(float);
    for (int l = 0; l < kNumLogicalLayers; ++l) {
        const auto& st = states_[l];
        if (!is_sparse_attn_layer(l)) {
            append(st.d_delta_state, delta_bytes);
            append(st.d_conv_state, conv_bytes);
        } else {
            append(st.d_k_cache, kv_bytes);
            append(st.d_v_cache, kv_bytes);
            append(st.d_ind_tail_k, kIndexerCompressRatio * kIndexerHeadDim * sizeof(float));
            append(st.d_ind_tail_pos, kIndexerCompressRatio * 3 * sizeof(int));
            append(st.d_ind_comp_k, static_cast<size_t>(max_groups) * kIndexerHeadDim * sizeof(float));
            append(st.d_ind_scores, static_cast<size_t>(max_groups) * sizeof(float));
            append(st.d_ind_topk, (kIndexerBudget / kIndexerCompressRatio) * sizeof(int));
            append(st.d_ind_nsel, sizeof(int));
        }
    }
    append(d_ple_conv_state_, static_cast<size_t>(kHcHiddenSize) * kPleConvStateLen * sizeof(float));
    if (has_mtp_ && d_mtp_k_cache_) {
        append(d_mtp_k_cache_, kv_bytes);
        append(d_mtp_v_cache_, kv_bytes);
        append(d_mtp_ind_tail_k_, kIndexerCompressRatio * kIndexerHeadDim * sizeof(float));
        append(d_mtp_ind_tail_pos_, kIndexerCompressRatio * 3 * sizeof(int));
        append(d_mtp_ind_comp_k_, static_cast<size_t>(max_groups) * kIndexerHeadDim * sizeof(float));
        append(d_mtp_ind_scores_, static_cast<size_t>(max_groups) * sizeof(float));
        append(d_mtp_ind_topk_, (kIndexerBudget / kIndexerCompressRatio) * sizeof(int));
        append(d_mtp_ind_nsel_, sizeof(int));
    }
    // Logits of the last prompt token, so a fully cached prompt can sample at once
    size_t off = out.size();
    size_t log_bytes = h_logits_.size() * sizeof(float);
    out.resize(off + log_bytes);
    std::memcpy(out.data() + off, h_logits_.data(), log_bytes);
}

size_t AgnesEngine::state_bytes() const {
    size_t total = 0;
    int max_groups = (cfg_.max_ctx + kIndexerCompressRatio - 1) / kIndexerCompressRatio;
    size_t kv_bytes = static_cast<size_t>(cfg_.max_ctx) * kAttnKVDim * sizeof(__half);
    size_t delta_bytes = static_cast<size_t>(kLinearNumVHeads) * kLinearHeadKDim * kLinearHeadVDim * sizeof(float);
    size_t conv_bytes = static_cast<size_t>(kLinearConvDim) * (kLinearConvKernel - 1) * sizeof(float);
    for (int l = 0; l < kNumLogicalLayers; ++l) {
        if (!is_sparse_attn_layer(l)) {
            total += delta_bytes + conv_bytes;
        } else {
            total += kv_bytes * 2
                   + kIndexerCompressRatio * kIndexerHeadDim * sizeof(float)
                   + kIndexerCompressRatio * 3 * sizeof(int)
                   + static_cast<size_t>(max_groups) * kIndexerHeadDim * sizeof(float)
                   + static_cast<size_t>(max_groups) * sizeof(float)
                   + (kIndexerBudget / kIndexerCompressRatio) * sizeof(int)
                   + sizeof(int);
        }
    }
    total += static_cast<size_t>(kHcHiddenSize) * kPleConvStateLen * sizeof(float);
    if (has_mtp_ && d_mtp_k_cache_) {
        total += kv_bytes * 2
               + kIndexerCompressRatio * kIndexerHeadDim * sizeof(float)
               + kIndexerCompressRatio * 3 * sizeof(int)
               + static_cast<size_t>(max_groups) * kIndexerHeadDim * sizeof(float)
               + static_cast<size_t>(max_groups) * sizeof(float)
               + (kIndexerBudget / kIndexerCompressRatio) * sizeof(int)
               + sizeof(int);
    }
    total += h_logits_.size() * sizeof(float);
    return total;
}

bool AgnesEngine::restore_state(const std::vector<uint8_t>& in) {
    // Refuse a cache from a different context size or MTP layout instead of
    // copying misaligned bytes. Caller then falls back to a normal prefill.
    if (in.size() != state_bytes()) return false;
    size_t pos = 0;
    auto take = [&](void* d_ptr, size_t bytes) {
        if (pos + bytes > in.size()) return;
        cudaMemcpyAsync(d_ptr, in.data() + pos, bytes, cudaMemcpyHostToDevice, compute_stream_);
        pos += bytes;
    };
    int max_groups = (cfg_.max_ctx + kIndexerCompressRatio - 1) / kIndexerCompressRatio;
    size_t kv_bytes = static_cast<size_t>(cfg_.max_ctx) * kAttnKVDim * sizeof(__half);
    size_t delta_bytes = static_cast<size_t>(kLinearNumVHeads) * kLinearHeadKDim * kLinearHeadVDim * sizeof(float);
    size_t conv_bytes = static_cast<size_t>(kLinearConvDim) * (kLinearConvKernel - 1) * sizeof(float);
    for (int l = 0; l < kNumLogicalLayers; ++l) {
        auto& st = states_[l];
        if (!is_sparse_attn_layer(l)) {
            take(st.d_delta_state, delta_bytes);
            take(st.d_conv_state, conv_bytes);
        } else {
            take(st.d_k_cache, kv_bytes);
            take(st.d_v_cache, kv_bytes);
            take(st.d_ind_tail_k, kIndexerCompressRatio * kIndexerHeadDim * sizeof(float));
            take(st.d_ind_tail_pos, kIndexerCompressRatio * 3 * sizeof(int));
            take(st.d_ind_comp_k, static_cast<size_t>(max_groups) * kIndexerHeadDim * sizeof(float));
            take(st.d_ind_scores, static_cast<size_t>(max_groups) * sizeof(float));
            take(st.d_ind_topk, (kIndexerBudget / kIndexerCompressRatio) * sizeof(int));
            take(st.d_ind_nsel, sizeof(int));
        }
    }
    take(d_ple_conv_state_, static_cast<size_t>(kHcHiddenSize) * kPleConvStateLen * sizeof(float));
    if (has_mtp_ && d_mtp_k_cache_) {
        take(d_mtp_k_cache_, kv_bytes);
        take(d_mtp_v_cache_, kv_bytes);
        take(d_mtp_ind_tail_k_, kIndexerCompressRatio * kIndexerHeadDim * sizeof(float));
        take(d_mtp_ind_tail_pos_, kIndexerCompressRatio * 3 * sizeof(int));
        take(d_mtp_ind_comp_k_, static_cast<size_t>(max_groups) * kIndexerHeadDim * sizeof(float));
        take(d_mtp_ind_scores_, static_cast<size_t>(max_groups) * sizeof(float));
        take(d_mtp_ind_topk_, (kIndexerBudget / kIndexerCompressRatio) * sizeof(int));
        take(d_mtp_ind_nsel_, sizeof(int));
    }
    size_t log_bytes = h_logits_.size() * sizeof(float);
    if (pos + log_bytes <= in.size()) {
        std::memcpy(h_logits_.data(), in.data() + pos, log_bytes);
        pos += log_bytes;
        // Restore GPU logits too so a fully cached prompt can sample at once
        cudaMemcpyAsync(d_logits_, h_logits_.data(), log_bytes, cudaMemcpyHostToDevice, compute_stream_);
    }
    cudaStreamSynchronize(compute_stream_);
    return true;
}

void AgnesEngine::reset_conversation_state() {
    for (int l = 0; l < kNumLogicalLayers; ++l) {
        auto& st = states_[l];
        if (!is_sparse_attn_layer(l)) {
            cu::check_cuda(cudaMemsetAsync(st.d_delta_state, 0,
                static_cast<size_t>(kLinearNumVHeads) * kLinearHeadKDim * kLinearHeadVDim * sizeof(float), compute_stream_), "zero delta");
            cu::check_cuda(cudaMemsetAsync(st.d_conv_state, 0,
                static_cast<size_t>(kLinearConvDim) * (kLinearConvKernel - 1) * sizeof(float), compute_stream_), "zero conv");
        } else {
            cu::check_cuda(cudaMemsetAsync(st.d_ind_tail_k, 0, kIndexerCompressRatio * kIndexerHeadDim * sizeof(float), compute_stream_), "zero ind tail");
            cu::check_cuda(cudaMemsetAsync(st.d_ind_nsel, 0, sizeof(int), compute_stream_), "zero nsel");
        }
    }
    if (d_ple_conv_state_) {
        cu::check_cuda(cudaMemsetAsync(d_ple_conv_state_, 0,
            static_cast<size_t>(kHcHiddenSize) * kPleConvStateLen * sizeof(float), compute_stream_), "zero ple conv");
    }
    if (has_mtp_ && d_mtp_ind_tail_k_) {
        cu::check_cuda(cudaMemsetAsync(d_mtp_ind_tail_k_, 0, kIndexerCompressRatio * kIndexerHeadDim * sizeof(float), compute_stream_), "zero mtp tail");
        cu::check_cuda(cudaMemsetAsync(d_mtp_ind_nsel_, 0, sizeof(int), compute_stream_), "zero mtp nsel");
    }
    mtp_kv_len_ = 0;
    active_ctx_len_.store(0);
}

bool AgnesEngine::init_expert_tiers(std::string* err) {
    std::string exp_path = cfg_.pack_dir + "/experts.bin";
    experts_fd_ = ::open(exp_path.c_str(), O_RDONLY);
    if (experts_fd_ < 0) {
        if (err) *err = "failed to open " + exp_path + " (run ./pack.sh to create the pack files)";
        return false;
    }
    if (!SafetensorsIndex::pread_fd(experts_fd_, 0, &exp_hdr_, sizeof(exp_hdr_)) ||
        exp_hdr_.magic != kPackMagicExperts) {
        if (err) *err = "invalid experts.bin header";
        return false;
    }
    {
        std::string rerr;
        if (ssd_reader_.open(exp_path, exp_hdr_.data_offset,
                             static_cast<uint64_t>(exp_hdr_.num_slots) * exp_hdr_.experts_per_slot,
                             exp_hdr_.expert_stride, 8, 32, &rerr)) {
            std::printf("  Expert disk reader: %d threads, %d buffers, %s I/O.\n",
                        ssd_reader_.num_threads(), ssd_reader_.num_buffers(),
                        ssd_reader_.direct_io() ? "direct" : "buffered");
        } else {
            std::printf("  Expert disk reader unavailable (%s); using single reads.\n", rerr.c_str());
        }
    }

    // 1. Allocate Tier-2 Host RAM cache safely within MemAvailable (never thrash!)
    HostMemInfo hm = query_host_mem();
    const uint64_t safety_host = 4ULL << 30; // reserve 4 GiB for OS/runtime
    const uint64_t one_slot_bytes = static_cast<uint64_t>(kNumExperts) * exp_hdr_.expert_stride; // 432 MiB
    const uint64_t full_bytes = static_cast<uint64_t>(exp_hdr_.num_slots) * one_slot_bytes;
    uint64_t ram_budget = (hm.available_bytes > safety_host) ? (hm.available_bytes - safety_host) : 0;
    if (cfg_.force_cpu_ram_experts) ram_budget = full_bytes;
    int cached_slots = static_cast<int>(std::min<uint64_t>(exp_hdr_.num_slots, ram_budget / one_slot_bytes));
    if (cfg_.expert_ram_slots >= 0) {
        cached_slots = std::min(cached_slots, std::min<int>(cfg_.expert_ram_slots, static_cast<int>(exp_hdr_.num_slots)));
    }

    if (cached_slots > 0) {
        size_t alloc_bytes = static_cast<size_t>(cached_slots) * one_slot_bytes;
        // Prefer standard malloc + madvise (safe on 32GB), pin only if small enough
        h_experts_ram_ = static_cast<uint8_t*>(std::aligned_alloc(4096, alloc_bytes));
        if (h_experts_ram_) {
            std::printf("  Loading %d/%u expert slots (%.2f GiB) into host RAM...\n",
                        cached_slots, exp_hdr_.num_slots, alloc_bytes / (1024.0 * 1024.0 * 1024.0));
            if (SafetensorsIndex::pread_fd(experts_fd_, exp_hdr_.data_offset, h_experts_ram_, alloc_bytes)) {
                h_experts_ram_bytes_ = alloc_bytes;
                h_experts_cached_slots_ = cached_slots;
                // Pin the host RAM expert cache for faster DMA.
                // Prefer one registration: cudaMemcpy fails if a copy crosses two separately
                // registered regions. If one call fails, fall back to chunks that are exact
                // multiples of expert_stride so no expert ever straddles a chunk boundary.
                size_t pinned_bytes = 0;
                if (cudaHostRegister(h_experts_ram_, alloc_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                    pinned_chunks_.push_back({h_experts_ram_, alloc_bytes});
                    pinned_bytes = alloc_bytes;
                } else {
                    cudaGetLastError();
                    const size_t kPinChunk = exp_hdr_.expert_stride * 512;
                    for (size_t off = 0; off < alloc_bytes; off += kPinChunk) {
                        size_t sz = std::min(kPinChunk, alloc_bytes - off);
                        if (cudaHostRegister(h_experts_ram_ + off, sz, cudaHostRegisterDefault) != cudaSuccess) {
                            cudaGetLastError();
                            break;
                        }
                        pinned_chunks_.push_back({h_experts_ram_ + off, sz});
                        pinned_bytes += sz;
                    }
                }
                h_experts_pinned_ = !pinned_chunks_.empty();
                std::printf("  Pinned %.2f / %.2f GiB of host expert cache for DMA.\n",
                            pinned_bytes / (1024.0 * 1024.0 * 1024.0),
                            alloc_bytes / (1024.0 * 1024.0 * 1024.0));
            } else {
                std::free(h_experts_ram_);
                h_experts_ram_ = nullptr;
            }
        }
    }
    if (h_experts_cached_slots_ < static_cast<int>(exp_hdr_.num_slots)) {
        std::printf("  Cold expert slots %d..%u will page cleanly from SSD.\n",
                    h_experts_cached_slots_, exp_hdr_.num_slots - 1);
    }

    // 2. Allocate staging ring in GPU VRAM for on-demand misses & predictive prefetch
    cu::check_cuda(cudaMalloc(&d_staging_pool_, static_cast<size_t>(kStagingSlots) * exp_hdr_.expert_stride), "alloc staging pool");
    for (int i = 0; i < kStagingSlots; ++i) {
        staging_tag_[i] = {-1, -1};
        staging_host_req_[i] = -1;
        cu::check_cuda(cudaEventCreateWithFlags(&staging_ready_[i], cudaEventDisableTiming), "create staging event");
        cu::check_cuda(cudaEventCreateWithFlags(&staging_free_[i], cudaEventDisableTiming), "create staging free event");
        cu::check_cuda(cudaEventCreateWithFlags(&staging_upload_done_[i], cudaEventDisableTiming), "create staging upload event");
    }

    // 3. Allocate Tier-1 GPU VRAM Hot Expert Cache dynamically based on FREE VRAM!
    size_t vfree = 0, vtotal = 0;
    cu::check_cuda(cudaMemGetInfo(&vfree, &vtotal), "cudaMemGetInfo");
    vram_total_bytes_ = vtotal;
    size_t safety_gpu = static_cast<size_t>(cfg_.vram_safety_mb) * 1024ULL * 1024ULL;
    size_t pool_budget = (vfree > safety_gpu) ? (vfree - safety_gpu) : 0;
    num_vram_cache_slots_ = static_cast<int>(pool_budget / exp_hdr_.expert_stride);
    if (num_vram_cache_slots_ > static_cast<int>(kTotalExpertSlots * kNumExperts)) {
        num_vram_cache_slots_ = kTotalExpertSlots * kNumExperts;
    }

    vram_lookup_.assign(kTotalExpertSlots * kNumExperts, -1);
    vram_slots_.resize(num_vram_cache_slots_);
    vram_ready_evt_.assign(std::max(0, num_vram_cache_slots_), nullptr);
    vram_pending_.assign(std::max(0, num_vram_cache_slots_), 0);
    for (int i = 0; i < num_vram_cache_slots_; ++i) {
        cu::check_cuda(cudaEventCreateWithFlags(&vram_ready_evt_[i], cudaEventDisableTiming), "create vram ready event");
    }
    cu::check_cuda(cudaEventCreateWithFlags(&rebalance_evt_, cudaEventDisableTiming), "create rebalance event");
    cu::check_cuda(cudaEventCreateWithFlags(&cpu_upload_evt_, cudaEventDisableTiming), "create cpu upload event");
    cu::check_cuda(cudaEventCreateWithFlags(&topk_evt_, cudaEventDisableTiming), "create topk event");
    cu::check_cuda(cudaEventCreateWithFlags(&sample_evt_, cudaEventDisableTiming), "create sample event");
    if (num_vram_cache_slots_ > 0) {
        size_t pbytes = static_cast<size_t>(num_vram_cache_slots_) * exp_hdr_.expert_stride;
        cu::check_cuda(cudaMalloc(&d_expert_pool_, pbytes), "alloc expert VRAM cache");
        for (int i = 0; i < num_vram_cache_slots_; ++i) {
            vram_slots_[i].d_ptr = d_expert_pool_ + static_cast<size_t>(i) * exp_hdr_.expert_stride;
        }
        std::printf("  GPU Expert VRAM Cache: %d slots (%.2f GiB / %.2f GiB free before safety)\n",
                    num_vram_cache_slots_, pbytes / (1024.0 * 1024.0 * 1024.0), vfree / (1024.0 * 1024.0 * 1024.0));
    }

    residency_.set_capacity(num_vram_cache_slots_);
    residency_.set_rebalance_interval(cfg_.rebalance_interval);

    // 4. Load persisted profile & warm-start top experts into VRAM immediately!
    std::string prof_err;
    if (residency_.load_profile(cfg_.profile_path, &prof_err)) {
        std::printf("  Loaded expert frequency profile from %s\n", cfg_.profile_path.c_str());
    } else {
        std::printf("  No saved profile at %s — starting cold (will learn & persist automatically).\n", cfg_.profile_path.c_str());
    }

    auto warm = residency_.rank_for_warmstart(num_vram_cache_slots_);
    std::vector<uint8_t> tmp(exp_hdr_.expert_stride);
    for (size_t i = 0; i < warm.size() && static_cast<int>(i) < num_vram_cache_slots_; ++i) {
        int s = warm[i].slot, e = warm[i].exp;
        bool from_ram = false;
        const uint8_t* src = nullptr;
        if (s < h_experts_cached_slots_) {
            src = h_experts_ram_ + (static_cast<size_t>(s) * kNumExperts + e) * exp_hdr_.expert_stride;
            from_ram = true;
        } else {
            load_expert_bytes_to_host(s, e, tmp.data(), from_ram);
            src = tmp.data();
        }
        cu::check_cuda(cudaMemcpy(vram_slots_[i].d_ptr, src, exp_hdr_.expert_stride, cudaMemcpyHostToDevice), "warmstart expert");
        vram_slots_[i].phys_slot = s;
        vram_slots_[i].exp_id = e;
        vram_lookup_[s * kNumExperts + e] = static_cast<int>(i);
        residency_.mark_resident(s, e, true);
    }
    std::printf("  Warm-pinned %zu experts into VRAM cache.\n", warm.size());
    return true;
}

static bool check_dir(const std::string& path, const char* what, std::string* err) {
    if (path.empty()) {
        if (err) *err = std::string(what) + " directory is not set. Use --" +
            (std::string(what) == "model" ? "model-dir" : "pack-dir") +
            " or the AGNES_" + (std::string(what) == "model" ? "MODEL" : "PACK") +
            "_DIR environment variable (see README.md).";
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(path, ec)) {
        if (err) *err = std::string(what) + " directory does not exist: " + path;
        return false;
    }
    return true;
}

bool AgnesEngine::load(const EngineConfig& cfg, std::string* err) {
    cfg_ = cfg;
    if (!check_dir(cfg_.model_dir, "model", err)) return false;
    if (!check_dir(cfg_.pack_dir, "pack", err)) return false;
    std::printf("=== Initializing Agnes-3.1-Flash Bare-Metal Engine ===\n");

    cudaDeviceProp prop{};
    cu::check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    gpu_name_ = prop.name;
    vram_total_bytes_ = prop.totalGlobalMem;
    std::printf("  GPU: %s (SM %d%d, %.1f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    cu::check_cuda(cudaStreamCreate(&compute_stream_), "create compute_stream");
    cu::check_cuda(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "create copy_stream");
    trace_ = (std::getenv("AGNES_TRACE") != nullptr);
    if (trace_) {
        for (int l = 0; l < kNumLogicalLayers; ++l) {
            for (int k = 0; k < 7; ++k) {
                cu::check_cuda(cudaEventCreate(&trace_ev_[l][k]), "create trace event");
            }
        }
    }
    cu::check_cuda(cudaEventCreate(&wait_evt_a_), "create wait event A");
    cu::check_cuda(cudaEventCreate(&wait_evt_b_), "create wait event B");

    if (!tokenizer_.load(cfg_.model_dir, err)) return false;
    std::printf("  Tokenizer loaded: vocab=%d\n", tokenizer_.vocab_size());
    // DRY sequence breakers: tokens containing newline/colon/quote/star and all
    // special tokens reset repetition detection.
    tok_is_breaker_.assign(tokenizer_.vocab_size(), 0);
    for (int id = 0; id < tokenizer_.vocab_size(); ++id) {
        if (tokenizer_.is_special(id)) { tok_is_breaker_[id] = 1; continue; }
        const std::string s = tokenizer_.decode_token(id);
        if (s.find('\n') != std::string::npos || s.find(':') != std::string::npos ||
            s.find('"') != std::string::npos || s.find('*') != std::string::npos) {
            tok_is_breaker_[id] = 1;
        }
    }

    if (!load_dense_blob(cfg_.pack_dir + "/dense.bin", false, err)) return false;
    build_layer_weight_cache();

    std::string mtp_err;
    if (cfg_.enable_mtp && load_dense_blob(cfg_.pack_dir + "/mtp_dense.bin", true, &mtp_err)) {
        build_mtp_weight_cache();
        has_mtp_ = true;
    } else {
        has_mtp_ = false;
        std::printf("  MTP disabled or not found.\n");
    }

    const std::string ngram_file = cfg_.ngram_path.empty() ? (cfg_.pack_dir + "/ngram.bin") : cfg_.ngram_path;
    if (!ngram_.open(ngram_file, cfg_.ngram_cache_mb, err)) {
        if (err) *err += " (run ./pack.sh to create ngram.bin)";
        return false;
    }
    std::printf("  N-gram store ready: RAM LRU cache=%zu MiB backed by %s.\n", cfg_.ngram_cache_mb, ngram_file.c_str());

    std::string vis_err;
    if (vision_.init(cfg_.pack_dir + "/vision.bin", &vis_err)) {
        std::printf("  Vision encoder ready (on-demand 27-layer ViT).\n");
    } else {
        std::printf("  Vision encoder unavailable: %s\n", vis_err.c_str());
    }

    if (!init_kv_and_states(err)) return false;
    if (!init_expert_tiers(err)) return false;
    if (cfg_.use_cuda_graphs) build_cuda_graphs();

    ready_.store(true);
    std::printf("=== Engine Ready ===\n");
    return true;
}

void AgnesEngine::build_cuda_graphs() {
    cu::check_cuda(cudaStreamCreateWithFlags(&cap_stream_, cudaStreamNonBlocking), "create capture stream");
    auto capture = [&](auto&& fn) -> cudaGraphExec_t {
        cu::check_cuda(cudaStreamBeginCapture(cap_stream_, cudaStreamCaptureModeThreadLocal), "begin capture");
        fn(cap_stream_);
        cudaGraph_t graph = nullptr;
        cu::check_cuda(cudaStreamEndCapture(cap_stream_, &graph), "end capture");
        cudaGraphExec_t exec = nullptr;
        cu::check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
        cudaGraphDestroy(graph);
        return exec;
    };
    g_attn_front_.assign(kNumPhysicalLayers, nullptr);
    g_mlp_front_.assign(kNumPhysicalLayers, nullptr);
    g_shared_.assign(kNumPhysicalLayers, nullptr);
    g_delta_.assign(kNumLogicalLayers, nullptr);
    for (int phys = 0; phys < kNumPhysicalLayers; ++phys) {
        const LayerWeights& lw = lw_[phys];
        g_attn_front_[phys] = capture([&](cudaStream_t cs) {
            cu::rmsnorm_1plus_grouped(d_h_, lw.attn_hc_norm, d_h_norm_, kHcHiddenSize, kHiddenSize, kRmsNormEps, cs);
            cu::quantize_x_q8(d_h_norm_, kHcHiddenSize, d_xq_, d_xdq_, cs);
            dense_gemv_silu_div_xq(lw.attn_hc_down, d_xq_, d_xdq_, d_hc_down_, kHcLowRank, kHcHiddenSize, static_cast<float>(kHcCount), cs);
            cu::quantize_x_q8(d_hc_down_, kHcLowRank, d_xq_, d_xdq_, cs);
            dense_gemv_xq(lw.attn_hc_up, d_xq_, d_xdq_, d_hc_up_, kHcHiddenSize, kHcLowRank, cs);
            cu::hc_mix_input(d_h_norm_, d_hc_up_, d_x_, kHcCount, kHiddenSize, cs);
            cu::f32_gemv(lw.attn_hc_inject, d_h_norm_, d_hc_inj_, kHcCount, kHcHiddenSize, cs);
        });
        g_mlp_front_[phys] = capture([&](cudaStream_t cs) {
            cu::rmsnorm_1plus_grouped(d_h_, lw.mlp_hc_norm, d_h_norm_, kHcHiddenSize, kHiddenSize, kRmsNormEps, cs);
            cu::quantize_x_q8(d_h_norm_, kHcHiddenSize, d_xq_, d_xdq_, cs);
            dense_gemv_silu_div_xq(lw.mlp_hc_down, d_xq_, d_xdq_, d_hc_down_, kHcLowRank, kHcHiddenSize, static_cast<float>(kHcCount), cs);
            cu::quantize_x_q8(d_hc_down_, kHcLowRank, d_xq_, d_xdq_, cs);
            dense_gemv_xq(lw.mlp_hc_up, d_xq_, d_xdq_, d_hc_up_, kHcHiddenSize, kHcLowRank, cs);
            cu::hc_mix_input(d_h_norm_, d_hc_up_, d_x_, kHcCount, kHiddenSize, cs);
            cu::f32_gemv(lw.mlp_hc_inject, d_h_norm_, d_hc_inj_, kHcCount, kHcHiddenSize, cs);
        });
        g_shared_[phys] = capture([&](cudaStream_t cs) {
            cu::quantize_x_q8(d_x_, kHiddenSize, d_xq_, d_xdq_, cs);
            dense_gate_up_silu2_xq(lw.sh_gate, lw.sh_up, d_xq_, d_xdq_, d_sh_gate_, kSharedIntermediate, kHiddenSize, cs);
            cu::f32_gemv(lw.sh_gate_w, d_x_, d_sh_sg_, 1, kHiddenSize, cs);
            cu::quantize_x_q8(d_sh_gate_, kSharedIntermediate, d_xq_, d_xdq_, cs);
            dense_gemv_sig_xq(lw.sh_down, d_xq_, d_xdq_, d_moe_out_, kHiddenSize, kSharedIntermediate, d_sh_sg_, cs);
        });
    }
    for (int l = 0; l < kNumLogicalLayers; ++l) {
        if (is_sparse_attn_layer(l)) continue;
        int phys = logical_to_physical(l);
        const LayerWeights& lw = lw_[phys];
        auto& st = states_[l];
        g_delta_[l] = capture([&](cudaStream_t cs) {
            cu::Q8Mat zmats[2] = {
                {lw.lin_qkv, d_qkv_, kLinearConvDim, kHiddenSize},
                {lw.lin_z, d_z_, kLinearValDim, kHiddenSize}};
            cu::quantize_x_q8(d_x_, kHiddenSize, d_xq_, d_xdq_, cs);
            dense_gemv_multi_xq(zmats, 2, d_xq_, d_xdq_, cs);
            cu::f32_gemv2(lw.lin_a, d_a_, lw.lin_b, d_b_, d_x_, kLinearNumVHeads, kHiddenSize, cs);
            cu::deltanet_conv_silu_step(st.d_conv_state, d_qkv_, lw.lin_conv_w, d_conv_out_, kLinearConvDim, kLinearConvKernel, cs);
            cu::deltanet_recurrence_step(d_conv_out_, d_z_, d_a_, d_b_, lw.lin_A_log, lw.lin_dt_bias, lw.lin_norm,
                                         st.d_delta_state, d_attn_out_, kLinearNumKHeads, kLinearNumVHeads, kLinearHeadKDim, kRmsNormEps, cs);
            cu::quantize_x_q8(d_attn_out_, kLinearValDim, d_xq_, d_xdq_, cs);
            dense_gemv_xq(lw.lin_out, d_xq_, d_xdq_, d_block_out_, kHiddenSize, kLinearValDim, cs);
            cu::hc_inject_residual(d_h_, d_block_out_, d_hc_inj_, d_h_, kHcCount, kHiddenSize, cs);
        });
    }
    use_graphs_ = true;
    std::printf("  CUDA graphs ready: %d attn-front, %d mlp-front, %d shared, %d deltanet.\n",
                kNumPhysicalLayers, kNumPhysicalLayers, kNumPhysicalLayers, kNumLogicalLayers - 12);
}

void AgnesEngine::embed_token_to_gpu(int token_id, float* d_out) {
    if (token_id < 0 || token_id >= kVocabSize) token_id = kTokEndOfText;
    size_t nb_per_row = kHiddenSize / 32;
    dequantize_q8_0(cpu_embed_tokens_.data() + static_cast<size_t>(token_id) * nb_per_row, kHiddenSize, h_embed_tmp_);
    cu::check_cuda(cudaMemcpyAsync(d_out, h_embed_tmp_, kHiddenSize * sizeof(float), cudaMemcpyHostToDevice, compute_stream_), "copy embed");
}

void AgnesEngine::load_expert_bytes_to_host(int phys_slot, int exp_id, uint8_t* dst, bool& from_ram) {
    if (phys_slot < h_experts_cached_slots_) {
        const uint8_t* src = h_experts_ram_ + (static_cast<size_t>(phys_slot) * kNumExperts + exp_id) * exp_hdr_.expert_stride;
        std::memcpy(dst, src, exp_hdr_.expert_stride);
        from_ram = true;
        total_ram_expert_reads_.fetch_add(1, std::memory_order_relaxed);
    } else {
        bool ok = false;
        const uint64_t idx = static_cast<uint64_t>(phys_slot) * kNumExperts + exp_id;
        int req = ssd_reader_.request(idx);
        if (req >= 0) {
            if (ssd_reader_.wait(req)) {
                std::memcpy(dst, ssd_reader_.data(req), exp_hdr_.expert_stride);
                ok = true;
            }
            ssd_reader_.release(req);
        }
        if (!ok) {
            uint64_t off = exp_hdr_.data_offset + idx * exp_hdr_.expert_stride;
            SafetensorsIndex::pread_fd(experts_fd_, off, dst, exp_hdr_.expert_stride);
        }
        from_ram = false;
        total_ssd_expert_reads_.fetch_add(1, std::memory_order_relaxed);
    }
}

bool AgnesEngine::submit_ssd_read(int phys_slot, int exp_id, bool demand) {
    if (phys_slot < 0 || phys_slot >= kTotalExpertSlots || exp_id < 0 || exp_id >= kNumExperts) return false;
    if (phys_slot < h_experts_cached_slots_) return false; // host RAM backed
    if (vram_lookup_[phys_slot * kNumExperts + exp_id] >= 0) return false;
    for (int i = 0; i < kStagingSlots; ++i) {
        if (staging_tag_[i].first == phys_slot && staging_tag_[i].second == exp_id) return false;
    }
    for (auto& p : ssd_pending_) {
        if (p.phys == phys_slot && p.exp == exp_id) {
            if (demand) p.demand = true;
            return false;
        }
    }
    int req = ssd_reader_.request(static_cast<uint64_t>(phys_slot) * kNumExperts + exp_id);
    if (req < 0) return false;
    ssd_pending_.push_back({phys_slot, exp_id, req, demand});
    return true;
}

void AgnesEngine::flush_ssd_reads(bool wait_demand_only) {
    if (ssd_pending_.empty()) return;
    std::vector<SsdPending> keep;
    keep.reserve(ssd_pending_.size());
    for (const auto& p : ssd_pending_) {
        int st = ssd_reader_.status(p.req);
        if (st < 3) {
            if (p.demand && wait_demand_only) {
                st = ssd_reader_.wait(p.req) ? 3 : 4;
            } else {
                keep.push_back(p);
                continue;
            }
        }
        if (st == 4) {
            // Read error: drop it. fetch_expert_gpu uses the synchronous fallback.
            ssd_reader_.release(p.req);
            continue;
        }
        int slot = staging_cursor_;
        staging_cursor_ = (staging_cursor_ + 1) % kStagingSlots;
        release_staging_slot(slot);
        staging_tag_[slot] = {-1, -1};
        cudaEventRecord(staging_free_[slot], compute_stream_);
        cudaStreamWaitEvent(copy_stream_, staging_free_[slot], 0);
        cudaMemcpyAsync(d_staging_pool_ + static_cast<size_t>(slot) * exp_hdr_.expert_stride,
                        ssd_reader_.data(p.req), exp_hdr_.expert_stride,
                        cudaMemcpyHostToDevice, copy_stream_);
        cudaEventRecord(staging_ready_[slot], copy_stream_);
        cudaEventRecord(staging_upload_done_[slot], copy_stream_);
        staging_tag_[slot] = {p.phys, p.exp};
        staging_host_req_[slot] = p.req;
        total_ssd_expert_reads_.fetch_add(1, std::memory_order_relaxed);
    }
    ssd_pending_.swap(keep);
}

void AgnesEngine::release_staging_slot(int slot) {
    if (staging_host_req_[slot] >= 0) {
        // The old host buffer is safe to reuse once its upload finished.
        cudaEventSynchronize(staging_upload_done_[slot]);
        ssd_reader_.release(staging_host_req_[slot]);
        staging_host_req_[slot] = -1;
    }
}

void AgnesEngine::issue_async_prefetch(int phys_slot, int exp_id) {
    if (phys_slot < 0 || phys_slot >= kTotalExpertSlots || exp_id < 0 || exp_id >= kNumExperts) return;
    if (vram_lookup_[phys_slot * kNumExperts + exp_id] >= 0) return;
    // Check if already staged
    for (int i = 0; i < kStagingSlots; ++i) {
        if (staging_tag_[i].first == phys_slot && staging_tag_[i].second == exp_id) return;
    }
    if (phys_slot >= h_experts_cached_slots_) {
        // SSD-backed prediction: start a parallel read now, upload on a later layer.
        submit_ssd_read(phys_slot, exp_id, false);
        return;
    }
    int slot = staging_cursor_;
    staging_cursor_ = (staging_cursor_ + 1) % kStagingSlots;
    release_staging_slot(slot);
    uint8_t* d_dst = d_staging_pool_ + static_cast<size_t>(slot) * exp_hdr_.expert_stride;
    const uint8_t* src = h_experts_ram_ + (static_cast<size_t>(phys_slot) * kNumExperts + exp_id) * exp_hdr_.expert_stride;
    // Do not overwrite a staging slot that compute-stream kernels may still read.
    cudaEventRecord(staging_free_[slot], compute_stream_);
    cudaStreamWaitEvent(copy_stream_, staging_free_[slot], 0);
    cudaMemcpyAsync(d_dst, src, exp_hdr_.expert_stride, cudaMemcpyHostToDevice, copy_stream_);
    cudaEventRecord(staging_ready_[slot], copy_stream_);
    staging_tag_[slot] = {phys_slot, exp_id};
    residency_.record_prefetch_issued(1);
}

const uint8_t* AgnesEngine::fetch_expert_gpu(int phys_slot, int exp_id, bool& was_resident, bool& was_prefetched) {
    if (trace_this_) trace_misses_ += 1.0;
    was_prefetched = false;
    int idx = vram_lookup_[phys_slot * kNumExperts + exp_id];
    if (idx >= 0) {
        was_resident = true;
        // A swap may still be copying this slot in on copy_stream; wait for it lazily.
        if (idx < static_cast<int>(vram_pending_.size()) && vram_pending_[idx]) {
            cudaStreamWaitEvent(compute_stream_, vram_ready_evt_[idx], 0);
            vram_pending_[idx] = 0;
        }
        return static_cast<const uint8_t*>(vram_slots_[idx].d_ptr);
    }
    was_resident = false;

    // Check staging ring (maybe already prefetched on copy_stream!)
    for (int i = 0; i < kStagingSlots; ++i) {
        if (staging_tag_[i].first == phys_slot && staging_tag_[i].second == exp_id) {
            was_prefetched = true;
            // Queue the wait on compute_stream without blocking the host.
            // Sample the real GPU wait time every 64 hits for telemetry only.
            static thread_local uint32_t sample_tick = 0;
            if ((sample_tick++ & 63u) == 0u) {
                cudaEventRecord(wait_evt_a_, compute_stream_);
                cudaStreamWaitEvent(compute_stream_, staging_ready_[i], 0);
                cudaEventRecord(wait_evt_b_, compute_stream_);
                cudaEventSynchronize(wait_evt_b_);
                float wait_ms = 0.0f;
                if (cudaEventElapsedTime(&wait_ms, wait_evt_a_, wait_evt_b_) == cudaSuccess) {
                    double wait_us = static_cast<double>(wait_ms) * 1000.0;
                    residency_.record_h2d_transfer(phys_slot, exp_id, wait_us, wait_us > 10.0);
                }
            } else {
                cudaStreamWaitEvent(compute_stream_, staging_ready_[i], 0);
            }
            return d_staging_pool_ + static_cast<size_t>(i) * exp_hdr_.expert_stride;
        }
    }

    // Demand miss -> stream via copy_stream into staging ring (no host wait)
    int slot = staging_cursor_;
    staging_cursor_ = (staging_cursor_ + 1) % kStagingSlots;
    release_staging_slot(slot);
    uint8_t* d_dst = d_staging_pool_ + static_cast<size_t>(slot) * exp_hdr_.expert_stride;

    if (trace_this_) trace_copies_ += 1.0;
    if (phys_slot < h_experts_cached_slots_) {
        const uint8_t* src = h_experts_ram_ + (static_cast<size_t>(phys_slot) * kNumExperts + exp_id) * exp_hdr_.expert_stride;
        // Ring reuse: wait until earlier compute consumers of this slot finish before overwriting.
        cudaEventRecord(staging_free_[slot], compute_stream_);
        cudaStreamWaitEvent(copy_stream_, staging_free_[slot], 0);
        cudaMemcpyAsync(d_dst, src, exp_hdr_.expert_stride, cudaMemcpyHostToDevice, copy_stream_);
        cudaEventRecord(staging_ready_[slot], copy_stream_);
        cudaStreamWaitEvent(compute_stream_, staging_ready_[slot], 0);
        total_ram_expert_reads_.fetch_add(1, std::memory_order_relaxed);
    } else {
        // SSD-backed slot: synchronous read into reusable host buffer, async H2D on compute_stream
        cudaEventRecord(staging_free_[slot], compute_stream_);
        cudaEventSynchronize(staging_free_[slot]);
        if (ssd_fallback_buf_.size() != exp_hdr_.expert_stride) {
            ssd_fallback_buf_.resize(exp_hdr_.expert_stride);
        }
        bool from_ram = false;
        load_expert_bytes_to_host(phys_slot, exp_id, ssd_fallback_buf_.data(), from_ram);
        cudaMemcpyAsync(d_dst, ssd_fallback_buf_.data(), exp_hdr_.expert_stride, cudaMemcpyHostToDevice, compute_stream_);
        cudaEventRecord(staging_ready_[slot], compute_stream_);
    }
    staging_tag_[slot] = {phys_slot, exp_id};
    return d_dst;
}

void AgnesEngine::apply_rebalance_swaps() {
    auto swaps = residency_.compute_decode_swaps(cfg_.adapt_swaps);
    apply_swaps(swaps, true);
}

void AgnesEngine::apply_swaps(const std::vector<SwapDecision>& swaps, bool wait_compute) {
    if (swaps.empty()) return;
    if (!cfg_.adapt_async) {
        // Synchronous mode: drain compute and copy streams before touching cache slots.
        cudaStreamSynchronize(compute_stream_);
        cudaStreamSynchronize(copy_stream_);
    } else if (wait_compute) {
        // Make the copy stream wait for the token's compute work without blocking the host.
        // Swapped-in slots are marked pending; their first use waits on the ready event.
        cudaEventRecord(rebalance_evt_, compute_stream_);
        cudaStreamWaitEvent(copy_stream_, rebalance_evt_, 0);
    }
    int swapped = 0;
    static std::vector<uint8_t> ssd_tmp;
    for (const auto& sw : swaps) {
        int ev_idx = vram_lookup_[sw.evict.slot * kNumExperts + sw.evict.exp];
        if (ev_idx < 0) continue;
        if (vram_lookup_[sw.load.slot * kNumExperts + sw.load.exp] >= 0) continue;
        // Note: any earlier copy into this cache slot is on copy_stream_ before ours,
        // so FIFO ordering makes the overwrite safe without a host wait.
        bool async_src = sw.load.slot < h_experts_cached_slots_;
        if (async_src) {
            const uint8_t* src = h_experts_ram_ + (static_cast<size_t>(sw.load.slot) * kNumExperts + sw.load.exp) * exp_hdr_.expert_stride;
            cudaMemcpyAsync(vram_slots_[ev_idx].d_ptr, src, exp_hdr_.expert_stride, cudaMemcpyHostToDevice, copy_stream_);
        } else {
            ssd_tmp.resize(exp_hdr_.expert_stride);
            bool from_ram = false;
            load_expert_bytes_to_host(sw.load.slot, sw.load.exp, ssd_tmp.data(), from_ram);
            cudaMemcpyAsync(vram_slots_[ev_idx].d_ptr, ssd_tmp.data(), exp_hdr_.expert_stride, cudaMemcpyHostToDevice, copy_stream_);
            cudaStreamSynchronize(copy_stream_);
        }
        cudaEventRecord(vram_ready_evt_[ev_idx], copy_stream_);
        vram_pending_[ev_idx] = cfg_.adapt_async ? 1 : 0;
        vram_lookup_[sw.evict.slot * kNumExperts + sw.evict.exp] = -1;
        residency_.mark_resident(sw.evict.slot, sw.evict.exp, false);
        vram_slots_[ev_idx].phys_slot = sw.load.slot;
        vram_slots_[ev_idx].exp_id = sw.load.exp;
        vram_lookup_[sw.load.slot * kNumExperts + sw.load.exp] = ev_idx;
        residency_.mark_resident(sw.load.slot, sw.load.exp, true);
        residency_.record_eviction(1);
        swapped++;
    }
    if (!cfg_.adapt_async && swapped > 0) cudaStreamSynchronize(copy_stream_);
}

void AgnesEngine::promote_last_token() {
    if (cfg_.promote_per_token <= 0) return;
    std::vector<ExpertId> wanted;
    wanted.reserve(kNumLogicalLayers * kNumExpertsPerTok);
    for (int l = 0; l < kNumLogicalLayers; ++l) {
        if (!last_topk_valid_[l]) continue;
        int phys = logical_to_physical(l);
        for (int k = 0; k < kNumExpertsPerTok; ++k) {
            int e = last_topk_[l][k];
            if (e >= 0 && e < kNumExperts) {
                wanted.push_back(ExpertId{static_cast<uint16_t>(phys), static_cast<uint16_t>(e)});
            }
        }
    }
    if (wanted.empty()) return;
    auto swaps = residency_.compute_promotions(wanted, cfg_.promote_per_token);
    apply_swaps(swaps, false);
}

void AgnesEngine::forward_token(
    int prev2_id, int prev1_id, int curr_id,
    int seq_pos, int pos_t, int pos_h, int pos_w,
    const float* override_embed_host,
    bool compute_logits) {
    cudaStream_t s = compute_stream_;
    trace_this_ = (trace_ && compute_logits);
    if (d_pos_args_ && h_pos_args_) {
        h_pos_args_[0] = pos_t;
        h_pos_args_[1] = pos_h;
        h_pos_args_[2] = pos_w;
        h_pos_args_[3] = seq_pos;
        cudaMemcpyAsync(d_pos_args_, h_pos_args_, 4 * sizeof(int), cudaMemcpyHostToDevice, s);
    }
    // Start the PLE n-gram SSD lookup early on a helper thread so its latency
    // overlaps with embedding and layer 0 instead of stalling layer 1.
    static const bool skip_ngram = (std::getenv("AGNES_SKIP_NGRAM") != nullptr);
    bool ple_dispatched = false;
    if (ngram_.is_open() && !skip_ngram) {
        dispatch_ple_lookup(prev2_id, prev1_id, curr_id);
        ple_dispatched = true;
    }
    // At the first decode step the compute stream is idle (sample_token synced it), so we can
    // promote last token's routed experts into VRAM on copy_stream while this token computes.
    if (decode_phase_ && compute_logits) promote_last_token();

    // 1. Token embedding -> repeat across 4 hyper-connection streams
    if (override_embed_host) {
        cu::check_cuda(cudaMemcpyAsync(d_x_, override_embed_host, kHiddenSize * sizeof(float), cudaMemcpyHostToDevice, s), "copy img embed");
    } else {
        embed_token_to_gpu(curr_id, d_x_);
    }
    cu::repeat_streams_f32(d_x_, d_h_, kHcCount, kHiddenSize, s);

    int prev_topk[kNumExpertsPerTok];
    int prev_k = 0;
    int prev_phys = -1;

    // 2. Run 48 logical decoder layers (layers 16-27 share physical slots 16-19!)
    for (int l = 0; l < kNumLogicalLayers; ++l) {
        int phys = logical_to_physical(l);
        auto& st = states_[l];
        const LayerWeights& lw = lw_[phys];
        if (trace_) cudaEventRecord(trace_ev_[l][0], s);

        // Optional PLE injection at logical layer 1 (layer_id == 2)
        if (l == kPleLayerIdx) {
            if (ple_dispatched) wait_ple_lookup();
            else if (skip_ngram) std::memset(h_ple_buf_, 0, kPleEmbedDim * sizeof(float));
            else ngram_.lookup_token(prev2_id, prev1_id, curr_id, h_ple_buf_);
            cu::check_cuda(cudaMemcpyAsync(d_ple_in_, h_ple_buf_, kPleEmbedDim * sizeof(float), cudaMemcpyHostToDevice, s), "copy ple");
            cu::quantize_x_q8(d_ple_in_, kPleEmbedDim, d_xq_, d_xdq_, s);
            dense_gemv_xq(lw.ple_key, d_xq_, d_xdq_, d_ple_k_, kHcHiddenSize, kPleEmbedDim, s);
            cu::rmsnorm_1plus_grouped(d_ple_k_, lw.ple_norm_key, d_ple_kn_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
            dense_gemv_xq(lw.ple_value, d_xq_, d_xdq_, d_ple_v_, kHiddenSize, kPleEmbedDim, s);
            cu::rmsnorm_1plus_grouped(d_h_, lw.ple_norm_query, d_ple_qn_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
            cu::ple_gate_f32(d_ple_kn_, d_ple_qn_, d_ple_v_, d_ple_gv_, kHcCount, kHiddenSize, s);
            cu::rmsnorm_1plus_grouped(d_ple_gv_, lw.ple_norm_conv, d_ple_gvn_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
            cu::ple_dilated_conv_step(d_ple_conv_state_, d_ple_gvn_, lw.ple_conv_w, d_ple_gv_,
                                      kHcHiddenSize, kPleConvStateLen, kPleConvKernel, kPleConvDilation, s);
            cu::add_inplace_f32(d_h_, d_ple_gv_, kHcHiddenSize, 1.0f, s);
        }

        // Attention hyper-connection mix
        if (use_graphs_) {
            cudaGraphLaunch(g_attn_front_[phys], s);
        } else {
            cu::rmsnorm_1plus_grouped(d_h_, lw.attn_hc_norm, d_h_norm_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
            cu::quantize_x_q8(d_h_norm_, kHcHiddenSize, d_xq_, d_xdq_, s);
            dense_gemv_silu_div_xq(lw.attn_hc_down, d_xq_, d_xdq_, d_hc_down_, kHcLowRank, kHcHiddenSize, static_cast<float>(kHcCount), s);
            cu::quantize_x_q8(d_hc_down_, kHcLowRank, d_xq_, d_xdq_, s);
            dense_gemv_xq(lw.attn_hc_up, d_xq_, d_xdq_, d_hc_up_, kHcHiddenSize, kHcLowRank, s);
            cu::hc_mix_input(d_h_norm_, d_hc_up_, d_x_, kHcCount, kHiddenSize, s);
            cu::f32_gemv(lw.attn_hc_inject, d_h_norm_, d_hc_inj_, kHcCount, kHcHiddenSize, s);
        }
        if (trace_) cudaEventRecord(trace_ev_[l][4], s);

        if (!is_sparse_attn_layer(l)) {
            // Gated DeltaNet
            if (use_graphs_ && g_delta_[l]) {
                cudaGraphLaunch(g_delta_[l], s);
                if (trace_) { cudaEventRecord(trace_ev_[l][5], s); cudaEventRecord(trace_ev_[l][1], s); }
            } else {
                cu::Q8Mat zmats[2] = {
                    {lw.lin_qkv, d_qkv_, kLinearConvDim, kHiddenSize},
                    {lw.lin_z, d_z_, kLinearValDim, kHiddenSize}};
                cu::quantize_x_q8(d_x_, kHiddenSize, d_xq_, d_xdq_, s);
                dense_gemv_multi_xq(zmats, 2, d_xq_, d_xdq_, s);
                cu::f32_gemv2(lw.lin_a, d_a_, lw.lin_b, d_b_, d_x_, kLinearNumVHeads, kHiddenSize, s);
                cu::deltanet_conv_silu_step(st.d_conv_state, d_qkv_, lw.lin_conv_w, d_conv_out_, kLinearConvDim, kLinearConvKernel, s);
                cu::deltanet_recurrence_step(
                    d_conv_out_, d_z_, d_a_, d_b_,
                    lw.lin_A_log, lw.lin_dt_bias, lw.lin_norm,
                    st.d_delta_state, d_attn_out_, kLinearNumKHeads, kLinearNumVHeads, kLinearHeadKDim, kRmsNormEps, s);
                cu::quantize_x_q8(d_attn_out_, kLinearValDim, d_xq_, d_xdq_, s);
                dense_gemv_xq(lw.lin_out, d_xq_, d_xdq_, d_block_out_, kHiddenSize, kLinearValDim, s);
                if (trace_) cudaEventRecord(trace_ev_[l][5], s);
                cu::hc_inject_residual(d_h_, d_block_out_, d_hc_inj_, d_h_, kHcCount, kHiddenSize, s);
                if (trace_) cudaEventRecord(trace_ev_[l][1], s);
            }
        } else {
            // Sparse Global Attention (QSA)
            cu::Q8Mat qkvm[3] = {
                {lw.q_proj, d_attn_q_, kAttnQDim * 2, kHiddenSize},
                {lw.k_proj, d_attn_k_, kAttnKVDim, kHiddenSize},
                {lw.v_proj, d_attn_v_, kAttnKVDim, kHiddenSize}};
            cu::quantize_x_q8(d_x_, kHiddenSize, d_xq_, d_xdq_, s);
            dense_gemv_multi_xq(qkvm, 3, d_xq_, d_xdq_, s);

            // q_proj outputs interleaved [head, (q_256, gate_256)] -> one launch for all heads
            cu::q_head_norm_rope_gate(d_attn_q_, lw.q_norm, d_conv_out_, d_z_, kAttnNumQHeads,
                                      kAttnHeadDim, kAttnRotaryDim, pos_t, pos_h, pos_w, kRopeTheta, kRmsNormEps, s);
            cu::rmsnorm_1plus_grouped(d_attn_k_, lw.k_norm, d_attn_k_, kAttnKVDim, kAttnHeadDim, kRmsNormEps, s);
            cu::apply_partial_mrope(d_attn_k_, kAttnNumKVHeads, kAttnHeadDim, kAttnRotaryDim, pos_t, pos_h, pos_w, kRopeTheta, s);
            cu::kv_store_fp16(d_attn_k_, d_attn_v_, st.d_k_cache, st.d_v_cache, seq_pos, kAttnNumKVHeads, kAttnHeadDim, cfg_.max_ctx, s);

            // Indexer (d_xq_ already holds the quantized block input from the qkv projection)
            dense_gemv_xq(lw.ind_qk, d_xq_, d_xdq_, d_ind_qk_, (kIndexerNHeads + kIndexerKVHeads) * kIndexerHeadDim, kHiddenSize, s);
            cu::rmsnorm_1plus_grouped(d_ind_qk_, lw.ind_q_norm,
                                      d_ind_qk_, kIndexerNHeads * kIndexerHeadDim, kIndexerHeadDim, kRmsNormEps, s);
            cu::apply_partial_mrope(d_ind_qk_, kIndexerNHeads, kIndexerHeadDim, kAttnRotaryDim, pos_t, pos_h, pos_w, kRopeTheta, s);
            cu::qsa_indexer_push_and_score(
                d_ind_qk_, d_ind_qk_ + kIndexerNHeads * kIndexerHeadDim,
                lw.ind_k_norm,
                st.d_ind_tail_k, st.d_ind_tail_pos, st.d_ind_comp_k, st.d_ind_scores,
                seq_pos, pos_t, pos_h, pos_w, kIndexerCompressRatio,
                kIndexerNHeads, kIndexerHeadDim, kAttnRotaryDim, kRopeTheta, kRmsNormEps,
                st.d_ind_topk, kIndexerBudget / kIndexerCompressRatio, st.d_ind_nsel, s);

            cu::sparse_gqa_decode_attn(
                d_conv_out_, d_z_, st.d_k_cache, st.d_v_cache,
                st.d_ind_topk, st.d_ind_nsel, seq_pos + 1, kIndexerCompressRatio,
                kAttnNumQHeads, kAttnNumKVHeads, kAttnHeadDim, cfg_.max_ctx, d_attn_out_,
                d_attn_scratch_, kAttnSplits, s);
            cu::quantize_x_q8(d_attn_out_, kAttnQDim, d_xq_, d_xdq_, s);
            dense_gemv_xq(lw.o_proj, d_xq_, d_xdq_, d_block_out_, kHiddenSize, kAttnQDim, s);
            if (trace_) cudaEventRecord(trace_ev_[l][5], s);
            cu::hc_inject_residual(d_h_, d_block_out_, d_hc_inj_, d_h_, kHcCount, kHiddenSize, s);
            if (trace_) cudaEventRecord(trace_ev_[l][1], s);
        }

        // MLP hyper-connection mix
        if (use_graphs_) {
            cudaGraphLaunch(g_mlp_front_[phys], s);
        } else {
            cu::rmsnorm_1plus_grouped(d_h_, lw.mlp_hc_norm, d_h_norm_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
            cu::quantize_x_q8(d_h_norm_, kHcHiddenSize, d_xq_, d_xdq_, s);
            dense_gemv_silu_div_xq(lw.mlp_hc_down, d_xq_, d_xdq_, d_hc_down_, kHcLowRank, kHcHiddenSize, static_cast<float>(kHcCount), s);
            cu::quantize_x_q8(d_hc_down_, kHcLowRank, d_xq_, d_xdq_, s);
            dense_gemv_xq(lw.mlp_hc_up, d_xq_, d_xdq_, d_hc_up_, kHcHiddenSize, kHcLowRank, s);
            cu::hc_mix_input(d_h_norm_, d_hc_up_, d_x_, kHcCount, kHiddenSize, s);
            cu::f32_gemv(lw.mlp_hc_inject, d_h_norm_, d_hc_inj_, kHcCount, kHcHiddenSize, s);
        }
        if (trace_) cudaEventRecord(trace_ev_[l][6], s);

        int* h_idx = h_topk_idx_;
        float* h_w = h_topk_w_;
        const bool need_cpu_x = (cfg_.cpu_fallback_frac_pct > 0 || h_experts_cached_slots_ < kNumPhysicalLayers);
        // Router (launch early to overlap with shared expert!)
        cu::f32_gemv(lw.router, d_x_, d_router_logits_, kNumExperts, kHiddenSize, s);
        cu::router_softmax_topk(d_router_logits_, kNumExperts, kNumExpertsPerTok, d_topk_idx_, d_topk_w_, s);

        // Copy top-8 indices/weights (and the block input for CPU experts) to pinned host memory
        // right after the router, then let the GPU run the shared expert while the host waits
        // only for these small copies.
        cudaMemcpyAsync(h_idx, d_topk_idx_, kNumExpertsPerTok * sizeof(int), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(h_w, d_topk_w_, kNumExpertsPerTok * sizeof(float), cudaMemcpyDeviceToHost, s);
        if (need_cpu_x) {
            cudaMemcpyAsync(h_cpu_x_, d_x_, kHiddenSize * sizeof(float), cudaMemcpyDeviceToHost, s);
        }
        cudaEventRecord(topk_evt_, s);

        // Always-on shared expert runs on GPU immediately (fused gate/up + inline sigmoid gate).
        if (use_graphs_) {
            cudaGraphLaunch(g_shared_[phys], s);
        } else {
            cu::quantize_x_q8(d_x_, kHiddenSize, d_xq_, d_xdq_, s);
            dense_gate_up_silu2_xq(lw.sh_gate, lw.sh_up, d_xq_, d_xdq_, d_sh_gate_, kSharedIntermediate, kHiddenSize, s);
            cu::f32_gemv(lw.sh_gate_w, d_x_, d_sh_sg_, 1, kHiddenSize, s);
            cu::quantize_x_q8(d_sh_gate_, kSharedIntermediate, d_xq_, d_xdq_, s);
            dense_gemv_sig_xq(lw.sh_down, d_xq_, d_xdq_, d_moe_out_, kHiddenSize, kSharedIntermediate, d_sh_sg_, s);
        }
        if (trace_) cudaEventRecord(trace_ev_[l][2], s);
        wait_event_spin(topk_evt_);

        // Decide which routed experts run on CPU: cold SSD experts always when enabled,
        // plus an optional share of RAM-resident misses to spread load off the PCIe link.
        uint8_t is_cpu[kNumExpertsPerTok] = {};
        int n_cpu = 0;
        for (int k = 0; k < kNumExpertsPerTok; ++k) {
            int e = h_idx[k];
            if (e < 0 || e >= kNumExperts) continue;
            if (vram_lookup_[phys * kNumExperts + e] >= 0) continue;
            bool staged = false;
            for (int i = 0; i < kStagingSlots; ++i) {
                if (staging_tag_[i].first == phys && staging_tag_[i].second == e) { staged = true; break; }
            }
            if (staged) continue;
            bool use_cpu = false;
            if (cfg_.cpu_fallback) {
                if (phys >= h_experts_cached_slots_) {
                    use_cpu = true;
                } else if (cfg_.cpu_fallback_frac_pct > 0) {
                    cpu_frac_rr_++;
                    use_cpu = static_cast<int>(cpu_frac_rr_ % 100u) < cfg_.cpu_fallback_frac_pct;
                }
            }
            if (use_cpu) { is_cpu[k] = 1; n_cpu++; }
        }

        // Queue all SSD-backed experts of this layer as parallel reads first.
        for (int k = 0; k < kNumExpertsPerTok; ++k) {
            if (is_cpu[k]) continue;
            submit_ssd_read(phys, h_idx[k], true);
        }
        // Wait for this layer's reads and upload each block as it lands.
        flush_ssd_reads(true);

        // Execute GPU experts: queue all copies first, then kernels so transfers overlap
        uint8_t was_res[kNumExpertsPerTok] = {};
        uint8_t was_pref[kNumExpertsPerTok] = {};
        const uint8_t* e_ptrs[kNumExpertsPerTok] = {};
        for (int k = 0; k < kNumExpertsPerTok; ++k) {
            if (is_cpu[k]) continue;
            bool res = false, pref = false;
            e_ptrs[k] = fetch_expert_gpu(phys, h_idx[k], res, pref);
            was_res[k] = res ? 1 : 0;
            was_pref[k] = pref ? 1 : 0;
        }
        // Prefetch next-layer predictions after demand copies are queued but before
        // launching the current layer's expert kernels, so copy/read work overlaps compute.
        if (l + 1 < kNumLogicalLayers && cfg_.prefetch_per_layer > 0) {
            int next_phys = logical_to_physical(l + 1);
            auto preds = residency_.predict_prefetch(phys, h_idx, kNumExpertsPerTok, next_phys, cfg_.prefetch_per_layer);
            for (int pe : preds) issue_async_prefetch(next_phys, pe);
        }
        // Execute all GPU experts of this layer in two batched launches instead of 16.
        cu::ExpertTask etasks[kNumExpertsPerTok];
        int n_gpu = 0;
        for (int k = 0; k < kNumExpertsPerTok; ++k) {
            if (is_cpu[k]) continue;
            const uint8_t* e_ptr = e_ptrs[k];
            etasks[n_gpu].gu = reinterpret_cast<const BlockQ4_G32*>(e_ptr);
            etasks[n_gpu].dn = reinterpret_cast<const BlockQ4_G32*>(e_ptr + kQ4GateUpBytes);
            etasks[n_gpu].w = h_w[k];
            n_gpu++;
        }
        if (n_gpu > 0) {
            cu::quantize_x_q8(d_x_, kHiddenSize, d_xq_, d_xdq_, s);
            cu::q4_g32_experts_gate_up_xq(etasks, n_gpu, d_xq_, d_xdq_, d_expert_inter8_, kMoeIntermediate, kHiddenSize, s);
            cu::quantize_x_q8(d_expert_inter8_, n_gpu * kMoeIntermediate, d_xq_, d_xdq_, s);
            cu::q4_g32_experts_down_xq(etasks, n_gpu, d_xq_, d_xdq_, d_moe_out_, kHiddenSize, kMoeIntermediate, s);
        }

        // Execute CPU-fallback experts on host threads while the GPU runs the queued experts.
        if (n_cpu > 0) {
            total_cpu_experts_.fetch_add(static_cast<uint64_t>(n_cpu), std::memory_order_relaxed);
            if (static_cast<int>(cpu_parts_.size()) < n_cpu * kHiddenSize) {
                cpu_parts_.resize(static_cast<size_t>(n_cpu) * kHiddenSize);
            }
            if (static_cast<int>(cpu_expert_tmp_.size()) < n_cpu) {
                cpu_expert_tmp_.resize(n_cpu);
            }
            // Resolve expert pointers without copying: RAM slots point into the pinned host pool.
            // Map CPU slot index c back to the routed top-k index k.
            int cpu_k[kNumExpertsPerTok] = {};
            {
                int c = 0;
                for (int k = 0; k < kNumExpertsPerTok; ++k) {
                    if (is_cpu[k]) cpu_k[c++] = k;
                }
            }
            const uint8_t* e_host[kNumExpertsPerTok] = {};
            float e_w[kNumExpertsPerTok] = {};
            int cpu_req[kNumExpertsPerTok];
            for (int c = 0; c < kNumExpertsPerTok; ++c) cpu_req[c] = -1;
            for (int c = 0; c < n_cpu; ++c) {
                int k = cpu_k[c];
                e_w[c] = h_w[k];
                if (phys < h_experts_cached_slots_) {
                    e_host[c] = h_experts_ram_ + (static_cast<size_t>(phys) * kNumExperts + h_idx[k]) * exp_hdr_.expert_stride;
                } else {
                    if (cpu_expert_tmp_[c].size() < exp_hdr_.expert_stride) {
                        cpu_expert_tmp_[c].resize(exp_hdr_.expert_stride);
                    }
                    // Start all SSD reads together so the reader pool runs them in parallel.
                    cpu_req[c] = ssd_reader_.request(static_cast<uint64_t>(phys) * kNumExperts + h_idx[k]);
                }
                std::fill(cpu_parts_.begin() + static_cast<size_t>(c) * kHiddenSize,
                          cpu_parts_.begin() + static_cast<size_t>(c + 1) * kHiddenSize, 0.0f);
            }
            for (int c = 0; c < n_cpu; ++c) {
                if (phys < h_experts_cached_slots_) continue;
                int k = cpu_k[c];
                bool loaded = false;
                if (cpu_req[c] >= 0) {
                    if (ssd_reader_.wait(cpu_req[c])) {
                        std::memcpy(cpu_expert_tmp_[c].data(), ssd_reader_.data(cpu_req[c]), exp_hdr_.expert_stride);
                        loaded = true;
                        total_ssd_expert_reads_.fetch_add(1, std::memory_order_relaxed);
                    }
                    ssd_reader_.release(cpu_req[c]);
                }
                if (!loaded) {
                    bool from_ram = false;
                    load_expert_bytes_to_host(phys, h_idx[k], cpu_expert_tmp_[c].data(), from_ram);
                }
                e_host[c] = cpu_expert_tmp_[c].data();
            }
            // Wait until the previous upload of h_cpu_out_ has been read by the GPU.
            cudaEventSynchronize(cpu_upload_evt_);
            uint64_t t_cpu0 = now_us();
            if (n_cpu == 1) {
                cpu_expert_forward(e_host[0], h_cpu_x_, cpu_parts_.data(), e_w[0]);
            } else {
                std::vector<std::thread> ths;
                ths.reserve(n_cpu);
                for (int c = 0; c < n_cpu; ++c) {
                    float* outp = cpu_parts_.data() + static_cast<size_t>(c) * kHiddenSize;
                    ths.emplace_back([&, c, outp] {
                        cpu_expert_forward(e_host[c], h_cpu_x_, outp, e_w[c]);
                    });
                }
                for (auto& t : ths) t.join();
            }
            if (trace_) trace_ms_[8] += static_cast<double>(now_us() - t_cpu0) * 1e-3;
            for (int i = 0; i < kHiddenSize; ++i) {
                float ssum = 0.0f;
                for (int c = 0; c < n_cpu; ++c) ssum += cpu_parts_[static_cast<size_t>(c) * kHiddenSize + i];
                h_cpu_out_[i] = ssum;
            }
            cudaMemcpyAsync(d_cpu_out_, h_cpu_out_, kHiddenSize * sizeof(float), cudaMemcpyHostToDevice, s);
            cudaEventRecord(cpu_upload_evt_, s);
            cu::add_inplace_f32(d_moe_out_, d_cpu_out_, kHiddenSize, 1.0f, s);
        }

        for (int k = 0; k < kNumExpertsPerTok; ++k) last_topk_[l][k] = h_idx[k];
        last_topk_valid_[l] = 1;
        residency_.record_activations(phys, prev_topk, prev_k, h_idx, kNumExpertsPerTok, was_res, true, was_pref, prev_phys, decode_phase_ && compute_logits);
        std::memcpy(prev_topk, h_idx, kNumExpertsPerTok * sizeof(int));
        prev_k = kNumExpertsPerTok;
        prev_phys = phys;

        // Inject MLP output back into 4-stream residual
        cu::hc_inject_residual(d_h_, d_moe_out_, d_hc_inj_, d_h_, kHcCount, kHiddenSize, s);
        if (trace_) cudaEventRecord(trace_ev_[l][3], s);
    }

    if (trace_ && compute_logits) {
        cudaEventSynchronize(trace_ev_[kNumLogicalLayers - 1][3]);
        // [0] attn hc front (0->4), [1] core attention (4->5), [2] attn inject (5->1),
        // [3] mlp hc front (1->6), [4] router+shared+topk (6->2), [5] experts+mlp inject (2->3)
        double seg[6] = {0, 0, 0, 0, 0, 0};
        int from[6] = {0, 4, 5, 1, 6, 2};
        int to[6] = {4, 5, 1, 6, 2, 3};
        for (int l = 0; l < kNumLogicalLayers; ++l) {
            for (int k = 0; k < 6; ++k) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, trace_ev_[l][from[k]], trace_ev_[l][to[k]]) == cudaSuccess) seg[k] += ms;
            }
        }
        for (int k = 0; k < 6; ++k) trace_ms_[k] += seg[k];
        trace_tokens_ += 1.0;
    }

    residency_.advance_step();
    if (decode_phase_ && compute_logits && residency_.should_rebalance()) {
        apply_rebalance_swaps();
    }

    if (compute_logits) {
        // Final hyper-connection mixer (no separate RMSNorm!) -> lm_head
        cu::rmsnorm_1plus_grouped(d_h_, final_hc_norm_, d_h_norm_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
        cu::quantize_x_q8(d_h_norm_, kHcHiddenSize, d_xq_, d_xdq_, s);
        dense_gemv_silu_div_xq(final_hc_down_, d_xq_, d_xdq_, d_hc_down_, kHcLowRank, kHcHiddenSize, static_cast<float>(kHcCount), s);
        cu::quantize_x_q8(d_hc_down_, kHcLowRank, d_xq_, d_xdq_, s);
        dense_gemv_xq(final_hc_up_, d_xq_, d_xdq_, d_hc_up_, kHcHiddenSize, kHcLowRank, s);
        cu::hc_mix_input(d_h_norm_, d_hc_up_, d_x_, kHcCount, kHiddenSize, s);
        cu::q8_0_gemv(lm_head_, d_x_, d_logits_, kVocabSize, kHiddenSize, s);
    }
}

int AgnesEngine::mtp_draft_token(int prev_tok_id, int seq_pos) {
    if (!has_mtp_) return -1;
    cudaStream_t s = compute_stream_;

    embed_token_to_gpu(prev_tok_id, d_mtp_e_);
    cu::rmsnorm_1plus_grouped(d_mtp_e_, mtp_w_.pre_fc_norm_embed, d_mtp_e_, kHiddenSize, kHiddenSize, kRmsNormEps, s);
    cu::rmsnorm_1plus_grouped(d_h_, mtp_w_.pre_fc_norm_hidden, d_mtp_h_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);

    // Mix 4-stream hidden -> [2048] via mtp.hyper_connection_mixer
    cu::rmsnorm_1plus_grouped(d_mtp_h_, mtp_w_.mix_hc_norm, d_h_norm_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
    cu::q8_0_gemv(mtp_w_.mix_hc_down, d_h_norm_, d_hc_down_, kHcLowRank, kHcHiddenSize, s);
    cu::silu_div_f32(d_hc_down_, kHcLowRank, static_cast<float>(kHcCount), s);
    cu::q8_0_gemv(mtp_w_.mix_hc_up, d_hc_down_, d_hc_up_, kHcHiddenSize, kHcLowRank, s);
    cu::hc_mix_input(d_h_norm_, d_hc_up_, d_mtp_mix_, kHcCount, kHiddenSize, s);

    cu::q8_0_gemv(mtp_w_.fc_embed, d_mtp_e_, d_mtp_x_, kHiddenSize, kHiddenSize, s);
    cu::q8_0_gemv_add(mtp_w_.fc_hidden, d_mtp_mix_, d_mtp_x_, kHiddenSize, kHiddenSize, 1.0f, s);
    cu::repeat_streams_f32(d_mtp_x_, d_mtp_h_, kHcCount, kHiddenSize, s);

    cu::rmsnorm_1plus_grouped(d_mtp_h_, mtp_w_.attn_hc_norm, d_h_norm_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
    cu::q8_0_gemv(mtp_w_.attn_hc_down, d_h_norm_, d_hc_down_, kHcLowRank, kHcHiddenSize, s);
    cu::silu_div_f32(d_hc_down_, kHcLowRank, static_cast<float>(kHcCount), s);
    cu::q8_0_gemv(mtp_w_.attn_hc_up, d_hc_down_, d_hc_up_, kHcHiddenSize, kHcLowRank, s);
    cu::hc_mix_input(d_h_norm_, d_hc_up_, d_x_, kHcCount, kHiddenSize, s);
    cu::f32_gemv(mtp_w_.attn_hc_inject, d_h_norm_, d_hc_inj_, kHcCount, kHcHiddenSize, s);

    cu::q8_0_gemv(mtp_w_.q_proj, d_x_, d_attn_q_, kAttnQDim * 2, kHiddenSize, s);
    cu::q8_0_gemv(mtp_w_.k_proj, d_x_, d_attn_k_, kAttnKVDim, kHiddenSize, s);
    cu::q8_0_gemv(mtp_w_.v_proj, d_x_, d_attn_v_, kAttnKVDim, kHiddenSize, s);
    cu::q_head_norm_rope_gate(d_attn_q_, mtp_w_.q_norm, d_conv_out_, d_z_, kAttnNumQHeads,
                              kAttnHeadDim, kAttnRotaryDim, seq_pos, seq_pos, seq_pos, kRopeTheta, kRmsNormEps, s);
    cu::rmsnorm_1plus_grouped(d_attn_k_, mtp_w_.k_norm, d_attn_k_, kAttnKVDim, kAttnHeadDim, kRmsNormEps, s);
    cu::apply_partial_mrope(d_attn_k_, kAttnNumKVHeads, kAttnHeadDim, kAttnRotaryDim, seq_pos, seq_pos, seq_pos, kRopeTheta, s);
    // Store MTP K/V contiguously in the MTP cache so attention only reads slots
    // written during this request (the MTP cache is not filled during prefill).
    if (mtp_kv_len_ >= cfg_.max_ctx) mtp_kv_len_ = 0;
    cu::kv_store_fp16(d_attn_k_, d_attn_v_, d_mtp_k_cache_, d_mtp_v_cache_, mtp_kv_len_, kAttnNumKVHeads, kAttnHeadDim, cfg_.max_ctx, s);
    cu::dense_gqa_decode_attn(d_conv_out_, d_z_, d_mtp_k_cache_, d_mtp_v_cache_, mtp_kv_len_ + 1, kAttnNumQHeads, kAttnNumKVHeads, kAttnHeadDim, cfg_.max_ctx, d_attn_out_, s);
    mtp_kv_len_++;
    cu::q8_0_gemv(mtp_w_.o_proj, d_attn_out_, d_block_out_, kHiddenSize, kAttnQDim, s);
    cu::hc_inject_residual(d_mtp_h_, d_block_out_, d_hc_inj_, d_mtp_h_, kHcCount, kHiddenSize, s);

    // MTP MoE
    cu::rmsnorm_1plus_grouped(d_mtp_h_, mtp_w_.mlp_hc_norm, d_h_norm_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
    cu::q8_0_gemv(mtp_w_.mlp_hc_down, d_h_norm_, d_hc_down_, kHcLowRank, kHcHiddenSize, s);
    cu::silu_div_f32(d_hc_down_, kHcLowRank, static_cast<float>(kHcCount), s);
    cu::q8_0_gemv(mtp_w_.mlp_hc_up, d_hc_down_, d_hc_up_, kHcHiddenSize, kHcLowRank, s);
    cu::hc_mix_input(d_h_norm_, d_hc_up_, d_x_, kHcCount, kHiddenSize, s);
    cu::f32_gemv(mtp_w_.mlp_hc_inject, d_h_norm_, d_hc_inj_, kHcCount, kHcHiddenSize, s);

    cu::f32_gemv(mtp_w_.router, d_x_, d_router_logits_, kNumExperts, kHiddenSize, s);
    cu::router_softmax_topk(d_router_logits_, kNumExperts, kNumExpertsPerTok, d_topk_idx_, d_topk_w_, s);
    cu::q8_0_gemv(mtp_w_.sh_gate, d_x_, d_sh_gate_, kSharedIntermediate, kHiddenSize, s);
    cu::q8_0_gemv(mtp_w_.sh_up, d_x_, d_sh_up_, kSharedIntermediate, kHiddenSize, s);
    cu::silu_mul_f32(d_sh_gate_, d_sh_up_, d_sh_gate_, kSharedIntermediate, s);
    cu::q8_0_gemv(mtp_w_.sh_down, d_sh_gate_, d_sh_out_, kHiddenSize, kSharedIntermediate, s);
    cu::f32_gemv(mtp_w_.sh_sg, d_x_, d_sh_sg_, 1, kHiddenSize, s);
    cu::sigmoid_scalar_mul_f32(d_sh_sg_, d_sh_out_, kHiddenSize, s);
    cudaMemcpyAsync(d_moe_out_, d_sh_out_, kHiddenSize * sizeof(float), cudaMemcpyDeviceToDevice, s);

    int h_idx[kNumExpertsPerTok]; float h_w[kNumExpertsPerTok];
    cudaMemcpyAsync(h_idx, d_topk_idx_, sizeof(h_idx), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_w, d_topk_w_, sizeof(h_w), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);

    uint8_t was_res[kNumExpertsPerTok] = {};
    for (int k = 0; k < kNumExpertsPerTok; ++k) {
        bool res = false, pref = false;
        const uint8_t* ep = fetch_expert_gpu(kMtpPhysicalSlot, h_idx[k], res, pref);
        was_res[k] = res ? 1 : 0;
        const BlockQ4_G32* w_gu = reinterpret_cast<const BlockQ4_G32*>(ep);
        const BlockQ4_G32* w_dn = reinterpret_cast<const BlockQ4_G32*>(ep + kQ4GateUpBytes);
        cu::q4_g32_gate_up_silu(w_gu, d_x_, d_exp_inter_, kMoeIntermediate, kHiddenSize, s);
        cu::q4_g32_gemv_add(w_dn, d_exp_inter_, d_moe_out_, kHiddenSize, kMoeIntermediate, h_w[k], s);
    }
    residency_.record_activations(kMtpPhysicalSlot, nullptr, 0, h_idx, kNumExpertsPerTok, was_res);
    cu::hc_inject_residual(d_mtp_h_, d_moe_out_, d_hc_inj_, d_mtp_h_, kHcCount, kHiddenSize, s);

    // Project MTP output stream 0 -> lm_head -> argmax
    cu::q8_0_gemv(lm_head_, d_mtp_h_, d_logits_, kVocabSize, kHiddenSize, s);
    cu::argmax_f32(d_logits_, kVocabSize, d_argmax_, s);
    int draft = 0;
    cudaMemcpyAsync(&draft, d_argmax_, sizeof(int), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    return draft;
}

void AgnesEngine::reset_penalty_history(const std::vector<int>& prompt_ids, int n_prompt, const GenerateParams& params) {
    int want = std::max(params.penalty_last_n, params.dry_penalty_last_n);
    want = std::max(0, std::min(want, kMaxPenaltyHistory));
    pen_tokens_.clear();
    pen_tokens_.reserve(static_cast<size_t>(want));
    int start = std::max(0, n_prompt - want);
    for (int i = start; i < n_prompt; ++i) pen_tokens_.push_back(prompt_ids[static_cast<size_t>(i)]);
}

void AgnesEngine::apply_sampling_penalties(const GenerateParams& params) {
    if (!d_pen_ids_ || !h_pen_ids_ || pen_tokens_.empty()) return;
    const float rp = (params.repeat_penalty > 0.0f) ? params.repeat_penalty : 1.0f;
    const bool use_std = (rp != 1.0f) || params.frequency_penalty != 0.0f || params.presence_penalty != 0.0f;
    const bool use_dry = params.dry_multiplier > 0.0f && params.dry_base >= 1.0f && params.dry_penalty_last_n > 0;
    if (!use_std && !use_dry) return;

    std::unordered_map<int, std::pair<int, float>> merged;
    if (use_std) {
        int last_n = std::max(0, std::min(params.penalty_last_n, kMaxPenaltyHistory));
        int start = std::max(0, static_cast<int>(pen_tokens_.size()) - last_n);
        for (int i = start; i < static_cast<int>(pen_tokens_.size()); ++i) {
            int id = pen_tokens_[static_cast<size_t>(i)];
            if (id >= 0 && id < kVocabSize) merged[id].first += 1;
        }
    }

    if (use_dry) {
        const int hist = static_cast<int>(pen_tokens_.size());
        int last_n = std::max(0, std::min(params.dry_penalty_last_n, kMaxPenaltyHistory));
        last_n = std::min(last_n, hist);
        const int allowed = std::max(0, params.dry_allowed_length);
        if (last_n > allowed) {
            auto rat = [&](int i) -> int { return pen_tokens_[static_cast<size_t>(hist - 1 - i)]; };
            int rep_limit = last_n;
            for (int i = 0; i < last_n; ++i) {
                int tok = rat(i);
                bool breaker = tok >= 0 && tok < static_cast<int>(tok_is_breaker_.size()) && tok_is_breaker_[tok];
                if (breaker) { rep_limit = i; break; }
            }
            if (rep_limit >= allowed) {
                // llama.cpp DRY: reverse Z-algorithm finds suffixes already seen earlier.
                std::vector<int> repeat_count(static_cast<size_t>(last_n), 0);
                const int last = last_n - 1;
                int rt = 0, lt = 0;
                for (int k = 1; k < last_n; ++k) {
                    if (k > rt) {
                        int n = 0;
                        while (n + k < last_n && rat(n) == rat(n + k)) ++n;
                        repeat_count[static_cast<size_t>(last - k)] = std::min(n, rep_limit);
                        if (n > 0) { lt = k; rt = k + n - 1; }
                    } else {
                        int p = k - lt;
                        int right_part_len = rt - k + 1;
                        if (repeat_count[static_cast<size_t>(last - p)] < right_part_len) {
                            int n = std::min(repeat_count[static_cast<size_t>(last - p)], rep_limit);
                            repeat_count[static_cast<size_t>(last - k)] = n;
                        } else {
                            int i = rt + 1;
                            while (i < last_n && rat(i) == rat(i - k)) i += 1;
                            int n = std::min(i - k, rep_limit);
                            repeat_count[static_cast<size_t>(last - k)] = n;
                            lt = k;
                            rt = i - 1;
                        }
                    }
                }
                std::unordered_map<int, int> max_rep;
                for (int i = 0; i < last_n - 1; ++i) {
                    int rl = repeat_count[static_cast<size_t>(i)];
                    if (rl >= allowed) {
                        int tok = rat(last_n - 2 - i);
                        auto it = max_rep.find(tok);
                        if (it == max_rep.end() || it->second < rl) max_rep[tok] = rl;
                    }
                }
                const float kLogFloatMax = 88.7228391f;
                int max_exp = 0;
                if (params.dry_base > 1.000001f) max_exp = static_cast<int>(kLogFloatMax / std::log(params.dry_base));
                for (const auto& kv : max_rep) {
                    int tok = kv.first;
                    if (tok < 0 || tok >= kVocabSize) continue;
                    if (tok < static_cast<int>(tok_is_breaker_.size()) && tok_is_breaker_[tok]) continue;
                    int exp = kv.second - allowed;
                    if (max_exp > 0 && exp > max_exp) exp = max_exp;
                    float pen = params.dry_multiplier * std::pow(params.dry_base, static_cast<float>(exp));
                    merged[tok].second += pen;
                }
            }
        }
    }

    int n_entries = 0;
    for (const auto& kv : merged) {
        if (n_entries >= kMaxPenaltyEntries) break;
        if (kv.first < 0 || kv.first >= kVocabSize) continue;
        h_pen_ids_[n_entries] = kv.first;
        h_pen_counts_[n_entries] = kv.second.first;
        h_pen_dry_[n_entries] = kv.second.second;
        n_entries++;
    }
    if (n_entries <= 0) return;

    cudaMemcpyAsync(d_pen_ids_, h_pen_ids_, static_cast<size_t>(n_entries) * sizeof(int), cudaMemcpyHostToDevice, compute_stream_);
    cudaMemcpyAsync(d_pen_counts_, h_pen_counts_, static_cast<size_t>(n_entries) * sizeof(int), cudaMemcpyHostToDevice, compute_stream_);
    cudaMemcpyAsync(d_pen_dry_, h_pen_dry_, static_cast<size_t>(n_entries) * sizeof(float), cudaMemcpyHostToDevice, compute_stream_);
    cu::apply_sampling_penalties(
        d_logits_, kVocabSize, d_pen_ids_, d_pen_counts_, d_pen_dry_, n_entries,
        use_std ? rp : 1.0f,
        use_std ? params.frequency_penalty : 0.0f,
        use_std ? params.presence_penalty : 0.0f,
        compute_stream_);
}

int AgnesEngine::sample_token(const GenerateParams& params, uint64_t& rng_state) {
    // xorshift64* PRNG on host; only one float goes to the GPU sampler.
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    float rand_u = static_cast<float>(static_cast<double>(rng_state * 2685821657736338717ULL) /
                                      static_cast<double>(UINT64_MAX));
    apply_sampling_penalties(params);
    if (params.json_mode) {
        const JsonGrammar base = json_grammar_;
        // Precompute valid first bytes in O(1) so we skip copying JsonGrammar for
        // tokens whose leading byte cannot possibly advance the current parser state.
        uint8_t first_ok[256] = {};
        for (int b = 0; b < 256; ++b) {
            char ch = static_cast<char>(b);
            JsonGrammar tmp = base;
            if (tmp.feed(&ch, 1)) first_ok[b] = 1;
        }
        const bool can_end_now = base.can_end();
        if (grammar_mask_.size() != static_cast<size_t>(kVocabSize)) grammar_mask_.assign(kVocabSize, 0);
        int allowed = 0;
        for (int i = 0; i < kVocabSize; ++i) {
            uint8_t ok = 0;
            if (tokenizer_.is_special(i)) {
                if ((i == kTokImEnd || i == kTokEndOfText) && can_end_now) ok = 1;
            } else {
                const std::string& s = tokenizer_.token_bytes(i);
                if (!s.empty() && first_ok[static_cast<unsigned char>(s[0])]) {
                    if (s.size() == 1) {
                        ok = 1;
                    } else {
                        JsonGrammar tmp = base;
                        if (tmp.feed(s.data(), s.size())) ok = 1;
                    }
                }
            }
            grammar_mask_[static_cast<size_t>(i)] = ok;
            allowed += ok;
        }
        if (!d_grammar_mask_) cu::check_cuda(cudaMalloc(&d_grammar_mask_, kVocabSize), "alloc grammar mask");
        if (allowed == 0) {
            return kTokImEnd;
        }
        cudaMemcpyAsync(d_grammar_mask_, grammar_mask_.data(), kVocabSize, cudaMemcpyHostToDevice, compute_stream_);
        cu::mask_logits_grammar(d_logits_, d_grammar_mask_, kVocabSize, compute_stream_);
    }
    float temperature = std::max(0.0f, params.temperature);
    float top_p = std::min(1.0f, std::max(0.0f, params.top_p));
    if (top_p <= 0.0f) top_p = 1.0f;
    int top_k = std::max(1, std::min(params.top_k > 0 ? params.top_k : 20, 128));
    cu::sample_topk_topp(d_logits_, kVocabSize, temperature, top_k, top_p,
                         rand_u, d_argmax_, d_sample_v_, d_sample_i_, compute_stream_);
    // Pinned destination + event spin: cudaStreamSynchronize on a pageable copy
    // added ~1.3 ms of host wake-up latency per token.
    cudaMemcpyAsync(h_sample_, d_argmax_, sizeof(int), cudaMemcpyDeviceToHost, compute_stream_);
    cudaEventRecord(sample_evt_, compute_stream_);
    wait_event_spin(sample_evt_);
    int sampled = *h_sample_;
    if (params.json_mode && !tokenizer_.is_special(sampled)) {
        JsonGrammar tmp = json_grammar_;
        const std::string& s = tokenizer_.token_bytes(sampled);
        if (tmp.feed(s.data(), s.size())) json_grammar_ = tmp;
    }
    return sampled;
}

bool AgnesEngine::ensure_batch_buffers() {
    if (batch_init_) return true;
    static_assert(kPrefillBatchCap == cu::kPromptBatchMax, "batch cap mismatch");
    const size_t C = kPrefillBatchCap;
    auto af = [](float*& p, size_t n) { cu::check_cuda(cudaMalloc(&p, n * sizeof(float)), "alloc batch buffer"); };
    af(b_h_, C * kHcHiddenSize); af(b_h_norm_, C * kHcHiddenSize);
    af(b_hc_down_, C * kHcLowRank); af(b_hc_up_, C * kHcHiddenSize);
    af(b_hc_inj_, C * kHcCount); af(b_x_, C * kHiddenSize); af(b_x_mlp_, C * kHiddenSize);
    af(b_hc_down_mlp_, C * kHcLowRank); af(b_hc_inj_mlp_, C * kHcCount);
    af(b_qkv_, C * kLinearConvDim); af(b_z_, C * kLinearValDim);
    af(b_a_, C * kLinearNumVHeads); af(b_b_, C * kLinearNumVHeads);
    af(b_conv_, kLinearConvDim);
    af(b_attn_out_, C * kAttnQDim); af(b_block_out_, C * kHiddenSize);
    af(b_attn_q_, C * (kAttnQDim * 2)); af(b_attn_k_, C * kAttnKVDim); af(b_attn_v_, C * kAttnKVDim);
    af(b_attn_norm_, kAttnQDim); af(b_gate_, kAttnQDim);
    af(b_router_logits_, C * kNumExperts); af(b_moe_out_, C * kHiddenSize);
    af(b_sh_gate_, C * kSharedIntermediate); af(b_sh_sg_, C);
    af(b_ple_in_, C * kPleEmbedDim); af(b_ple_k_, C * kHcHiddenSize); af(b_ple_v_, C * kHiddenSize);
    af(b_ple_kn_, C * kHcHiddenSize); af(b_ple_qn_, C * kHcHiddenSize); af(b_ple_gv_, C * kHcHiddenSize);
    af(b_ple_gvn_, C * kHcHiddenSize); af(b_ple_out_, C * kHcHiddenSize);
    af(b_dx_, C * 256); af(b_dx2_, C * 256);
    af(b_int_dx_, C * kNumExpertsPerTok * (kMoeIntermediate / 32));
    af(b_exp_inter_, C * kNumExpertsPerTok * kMoeIntermediate);
    af(b_cpu_out_, C * kHiddenSize);
    cu::check_cuda(cudaMalloc(&b_xq_, C * kHcHiddenSize), "alloc batch xq");
    cu::check_cuda(cudaMalloc(&b_int_xq_, C * kNumExpertsPerTok * kMoeIntermediate), "alloc batch int xq");
    cu::check_cuda(cudaMalloc(&b_topk_idx_, C * kNumExpertsPerTok * sizeof(int)), "alloc batch topk idx");
    af(b_topk_w_, C * kNumExpertsPerTok);
    cu::check_cuda(cudaMalloc(&b_exp_ptrs_, C * kNumExpertsPerTok * sizeof(uint8_t*)), "alloc batch exp ptrs");
    cu::check_cuda(cudaMalloc(&b_csr_off_, (C * kNumExpertsPerTok + 1) * sizeof(int)), "alloc batch csr");
    cu::check_cuda(cudaMalloc(&b_assign_tok_, C * kNumExpertsPerTok * sizeof(int)), "alloc batch asg tok");
    af(b_assign_w_, C * kNumExpertsPerTok);
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&b_h_topk_idx_), C * kNumExpertsPerTok * sizeof(int), cudaHostAllocDefault), "alloc batch h topk idx");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&b_h_topk_w_), C * kNumExpertsPerTok * sizeof(float), cudaHostAllocDefault), "alloc batch h topk w");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&b_h_x_), C * kHiddenSize * sizeof(float), cudaHostAllocDefault), "alloc batch h x");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&b_h_moe_), C * kHiddenSize * sizeof(float), cudaHostAllocDefault), "alloc batch h moe");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&b_h_cpu_out_), C * kHiddenSize * sizeof(float), cudaHostAllocDefault), "alloc batch h cpu out");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&b_h_exp_ptrs_), C * kNumExpertsPerTok * sizeof(uint8_t*), cudaHostAllocDefault), "alloc batch h exp ptrs");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&b_h_csr_off_), (C * kNumExpertsPerTok + 1) * sizeof(int), cudaHostAllocDefault), "alloc batch h csr");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&b_h_assign_tok_), C * kNumExpertsPerTok * sizeof(int), cudaHostAllocDefault), "alloc batch h asg tok");
    cu::check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&b_h_assign_w_), C * kNumExpertsPerTok * sizeof(float), cudaHostAllocDefault), "alloc batch h asg w");
    batch_init_ = true;
    return true;
}

// Process T prompt tokens (text only, T <= 8) through all layers with batched dense
// projections, shared expert and grouped routed experts. Stateful attention parts
// (DeltaNet recurrence/conv, QSA indexer/KV) still update per token in order.
void AgnesEngine::prefill_batch(const std::vector<int>& prompt_ids, int start, int T, bool compute_logits) {
    if (T < 2 || T > kPrefillBatchCap) return;
    ensure_batch_buffers();
    cudaStream_t s = compute_stream_;
    static const bool skip_ngram = (std::getenv("AGNES_SKIP_NGRAM") != nullptr);

    // PLE n-gram lookups for all tokens before the layer loop.
    std::vector<float> ple_host;
    if (ngram_.is_open() && !skip_ngram) {
        ple_host.assign(static_cast<size_t>(T) * kPleEmbedDim, 0.0f);
        for (int t = 0; t < T; ++t) {
            int gi = start + t;
            int p2 = (gi >= 2) ? prompt_ids[gi - 2] : kTokEndOfText;
            int p1 = (gi >= 1) ? prompt_ids[gi - 1] : kTokEndOfText;
            int c = prompt_ids[gi];
            ngram_.lookup_token(p2, p1, c, ple_host.data() + static_cast<size_t>(t) * kPleEmbedDim);
        }
    } else {
        ple_host.assign(static_cast<size_t>(T) * kPleEmbedDim, 0.0f);
    }

    // Token embeddings -> 4-stream residual per token. Dequantize all rows into one
    // host staging buffer first (the single-token helper reuses h_embed_tmp_).
    {
        std::vector<float> emb_host(static_cast<size_t>(T) * kHiddenSize);
        const size_t nb_row = kHiddenSize / 32;
        for (int t = 0; t < T; ++t) {
            int tok = prompt_ids[start + t];
            if (tok < 0 || tok >= kVocabSize) tok = kTokEndOfText;
            dequantize_q8_0(cpu_embed_tokens_.data() + static_cast<size_t>(tok) * nb_row, kHiddenSize,
                            emb_host.data() + static_cast<size_t>(t) * kHiddenSize);
        }
        cu::check_cuda(cudaMemcpy(b_ple_out_, emb_host.data(), emb_host.size() * sizeof(float), cudaMemcpyHostToDevice), "copy batch embeds");
        for (int t = 0; t < T; ++t) {
            cu::repeat_streams_f32(b_ple_out_ + static_cast<size_t>(t) * kHiddenSize,
                                   b_h_ + static_cast<size_t>(t) * kHcHiddenSize, kHcCount, kHiddenSize, s);
        }
    }

    std::vector<int> prev_idx(static_cast<size_t>(T) * kNumExpertsPerTok, 0);
    std::vector<int> prev_phys(T, -1);

    for (int l = 0; l < kNumLogicalLayers; ++l) {
        int phys = logical_to_physical(l);
        auto& st = states_[l];
        const LayerWeights& lw = lw_[phys];

        // ---- PLE injection at logical layer 1 ----
        if (l == kPleLayerIdx) {
            cudaMemcpyAsync(b_ple_in_, ple_host.data(), static_cast<size_t>(T) * kPleEmbedDim * sizeof(float), cudaMemcpyHostToDevice, s);
            cu::quantize_x_q8_batch(b_ple_in_, kPleEmbedDim, T, b_xq_, b_dx_, s);
            dense_gemv_batch_xq(lw.ple_key, b_xq_, b_dx_, b_ple_k_, kHcHiddenSize, kPleEmbedDim, T, s);
            dense_gemv_batch_xq(lw.ple_value, b_xq_, b_dx_, b_ple_v_, kHiddenSize, kPleEmbedDim, T, s);
            for (int t = 0; t < T; ++t) {
                size_t th = static_cast<size_t>(t) * kHcHiddenSize;
                cu::rmsnorm_1plus_grouped(b_ple_k_ + th, lw.ple_norm_key, b_ple_kn_ + th, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
                cu::rmsnorm_1plus_grouped(b_h_ + th, lw.ple_norm_query, b_ple_qn_ + th, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
                cu::ple_gate_f32(b_ple_kn_ + th, b_ple_qn_ + th, b_ple_v_ + static_cast<size_t>(t) * kHiddenSize,
                                 b_ple_gv_ + th, kHcCount, kHiddenSize, s);
                cu::rmsnorm_1plus_grouped(b_ple_gv_ + th, lw.ple_norm_conv, b_ple_gvn_ + th, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
                // The conv kernel accumulates (+=) into out_add, so reuse the gate
                // output buffer the same way the single-token path does.
                cu::ple_dilated_conv_step(d_ple_conv_state_, b_ple_gvn_ + th, lw.ple_conv_w, b_ple_gv_ + th,
                                          kHcHiddenSize, kPleConvStateLen, kPleConvKernel, kPleConvDilation, s);
                cu::add_inplace_f32(b_h_ + th, b_ple_gv_ + th, kHcHiddenSize, 1.0f, s);
            }
        }

        // ---- Attention hyper-connection front (batched) ----
        for (int t = 0; t < T; ++t) {
            size_t th = static_cast<size_t>(t) * kHcHiddenSize;
            cu::rmsnorm_1plus_grouped(b_h_ + th, lw.attn_hc_norm, b_h_norm_ + th, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
        }
        cu::quantize_x_q8_batch(b_h_norm_, kHcHiddenSize, T, b_xq_, b_dx_, s);
        dense_gemv_batch_xq(lw.attn_hc_down, b_xq_, b_dx_, b_hc_down_, kHcLowRank, kHcHiddenSize, T, s);
        for (int t = 0; t < T; ++t) cu::silu_div_f32(b_hc_down_ + static_cast<size_t>(t) * kHcLowRank, kHcLowRank, static_cast<float>(kHcCount), s);
        cu::quantize_x_q8_batch(b_hc_down_, kHcLowRank, T, b_xq_, b_dx_, s);
        dense_gemv_batch_xq(lw.attn_hc_up, b_xq_, b_dx_, b_hc_up_, kHcHiddenSize, kHcLowRank, T, s);
        for (int t = 0; t < T; ++t) {
            size_t th = static_cast<size_t>(t) * kHcHiddenSize;
            cu::hc_mix_input(b_h_norm_ + th, b_hc_up_ + th, b_x_ + static_cast<size_t>(t) * kHiddenSize, kHcCount, kHiddenSize, s);
        }
        cu::f32_gemv_batch(lw.attn_hc_inject, b_h_norm_, b_hc_inj_, kHcCount, kHcHiddenSize, T, s);

        // ---- Attention block ----
        if (!is_sparse_attn_layer(l)) {
            cu::quantize_x_q8_batch(b_x_, kHiddenSize, T, b_xq_, b_dx_, s);
            dense_gemv_batch_xq(lw.lin_qkv, b_xq_, b_dx_, b_qkv_, kLinearConvDim, kHiddenSize, T, s);
            dense_gemv_batch_xq(lw.lin_z, b_xq_, b_dx_, b_z_, kLinearValDim, kHiddenSize, T, s);
            cu::f32_gemv_batch(lw.lin_a, b_x_, b_a_, kLinearNumVHeads, kHiddenSize, T, s);
            cu::f32_gemv_batch(lw.lin_b, b_x_, b_b_, kLinearNumVHeads, kHiddenSize, T, s);
            for (int t = 0; t < T; ++t) {
                cu::deltanet_conv_silu_step(st.d_conv_state, b_qkv_ + static_cast<size_t>(t) * kLinearConvDim,
                                            lw.lin_conv_w, b_conv_, kLinearConvDim, kLinearConvKernel, s);
                cu::deltanet_recurrence_step(b_conv_, b_z_ + static_cast<size_t>(t) * kLinearValDim,
                    b_a_ + static_cast<size_t>(t) * kLinearNumVHeads, b_b_ + static_cast<size_t>(t) * kLinearNumVHeads,
                    lw.lin_A_log, lw.lin_dt_bias, lw.lin_norm, st.d_delta_state,
                    b_attn_out_ + static_cast<size_t>(t) * kLinearValDim,
                    kLinearNumKHeads, kLinearNumVHeads, kLinearHeadKDim, kRmsNormEps, s);
            }
            cu::quantize_x_q8_batch(b_attn_out_, kLinearValDim, T, b_xq_, b_dx_, s);
            dense_gemv_batch_xq(lw.lin_out, b_xq_, b_dx_, b_block_out_, kHiddenSize, kLinearValDim, T, s);
            for (int t = 0; t < T; ++t) {
                size_t th = static_cast<size_t>(t) * kHcHiddenSize;
                cu::hc_inject_residual(b_h_ + th, b_block_out_ + static_cast<size_t>(t) * kHiddenSize,
                                       b_hc_inj_ + static_cast<size_t>(t) * kHcCount, b_h_ + th, kHcCount, kHiddenSize, s);
            }
        } else {
            cu::quantize_x_q8_batch(b_x_, kHiddenSize, T, b_xq_, b_dx_, s);
            dense_gemv_batch_xq(lw.q_proj, b_xq_, b_dx_, b_attn_q_, kAttnQDim * 2, kHiddenSize, T, s);
            dense_gemv_batch_xq(lw.k_proj, b_xq_, b_dx_, b_attn_k_, kAttnKVDim, kHiddenSize, T, s);
            dense_gemv_batch_xq(lw.v_proj, b_xq_, b_dx_, b_attn_v_, kAttnKVDim, kHiddenSize, T, s);
            for (int t = 0; t < T; ++t) {
                int pos = start + t;
                float* k_t = b_attn_k_ + static_cast<size_t>(t) * kAttnKVDim;
                float* v_t = b_attn_v_ + static_cast<size_t>(t) * kAttnKVDim;
                cu::q_head_norm_rope_gate(b_attn_q_ + static_cast<size_t>(t) * (kAttnQDim * 2), lw.q_norm,
                                          b_attn_norm_, b_gate_, kAttnNumQHeads, kAttnHeadDim, kAttnRotaryDim,
                                          pos, pos, pos, kRopeTheta, kRmsNormEps, s);
                cu::rmsnorm_1plus_grouped(k_t, lw.k_norm, k_t, kAttnKVDim, kAttnHeadDim, kRmsNormEps, s);
                cu::apply_partial_mrope(k_t, kAttnNumKVHeads, kAttnHeadDim, kAttnRotaryDim, pos, pos, pos, kRopeTheta, s);
                cu::kv_store_fp16(k_t, v_t, st.d_k_cache, st.d_v_cache, pos, kAttnNumKVHeads, kAttnHeadDim, cfg_.max_ctx, s);
                dense_gemv_xq(lw.ind_qk, b_xq_ + static_cast<size_t>(t) * kHiddenSize,
                              b_dx_ + static_cast<size_t>(t) * (kHiddenSize / 32), d_ind_qk_,
                              (kIndexerNHeads + kIndexerKVHeads) * kIndexerHeadDim, kHiddenSize, s);
                cu::rmsnorm_1plus_grouped(d_ind_qk_, lw.ind_q_norm, d_ind_qk_,
                                          kIndexerNHeads * kIndexerHeadDim, kIndexerHeadDim, kRmsNormEps, s);
                cu::apply_partial_mrope(d_ind_qk_, kIndexerNHeads, kIndexerHeadDim, kAttnRotaryDim, pos, pos, pos, kRopeTheta, s);
                cu::qsa_indexer_push_and_score(d_ind_qk_, d_ind_qk_ + kIndexerNHeads * kIndexerHeadDim, lw.ind_k_norm,
                    st.d_ind_tail_k, st.d_ind_tail_pos, st.d_ind_comp_k, st.d_ind_scores,
                    pos, pos, pos, pos, kIndexerCompressRatio, kIndexerNHeads, kIndexerHeadDim, kAttnRotaryDim,
                    kRopeTheta, kRmsNormEps, st.d_ind_topk, kIndexerBudget / kIndexerCompressRatio, st.d_ind_nsel, s);
                cu::sparse_gqa_decode_attn(b_attn_norm_, b_gate_, st.d_k_cache, st.d_v_cache,
                    st.d_ind_topk, st.d_ind_nsel, pos + 1, kIndexerCompressRatio,
                    kAttnNumQHeads, kAttnNumKVHeads, kAttnHeadDim, cfg_.max_ctx,
                    b_attn_out_ + static_cast<size_t>(t) * kAttnQDim, d_attn_scratch_, kAttnSplits, s);
            }
            cu::quantize_x_q8_batch(b_attn_out_, kAttnQDim, T, b_xq_, b_dx_, s);
            dense_gemv_batch_xq(lw.o_proj, b_xq_, b_dx_, b_block_out_, kHiddenSize, kAttnQDim, T, s);
            for (int t = 0; t < T; ++t) {
                size_t th = static_cast<size_t>(t) * kHcHiddenSize;
                cu::hc_inject_residual(b_h_ + th, b_block_out_ + static_cast<size_t>(t) * kHiddenSize,
                                       b_hc_inj_ + static_cast<size_t>(t) * kHcCount, b_h_ + th, kHcCount, kHiddenSize, s);
            }
        }

        // ---- MLP hyper-connection front (batched) ----
        for (int t = 0; t < T; ++t) {
            size_t th = static_cast<size_t>(t) * kHcHiddenSize;
            cu::rmsnorm_1plus_grouped(b_h_ + th, lw.mlp_hc_norm, b_h_norm_ + th, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
        }
        cu::quantize_x_q8_batch(b_h_norm_, kHcHiddenSize, T, b_xq_, b_dx_, s);
        dense_gemv_batch_xq(lw.mlp_hc_down, b_xq_, b_dx_, b_hc_down_, kHcLowRank, kHcHiddenSize, T, s);
        for (int t = 0; t < T; ++t) cu::silu_div_f32(b_hc_down_ + static_cast<size_t>(t) * kHcLowRank, kHcLowRank, static_cast<float>(kHcCount), s);
        cu::quantize_x_q8_batch(b_hc_down_, kHcLowRank, T, b_xq_, b_dx_, s);
        dense_gemv_batch_xq(lw.mlp_hc_up, b_xq_, b_dx_, b_hc_up_, kHcHiddenSize, kHcLowRank, T, s);
        for (int t = 0; t < T; ++t) {
            size_t th = static_cast<size_t>(t) * kHcHiddenSize;
            cu::hc_mix_input(b_h_norm_ + th, b_hc_up_ + th, b_x_mlp_ + static_cast<size_t>(t) * kHiddenSize, kHcCount, kHiddenSize, s);
        }
        cu::f32_gemv_batch(lw.mlp_hc_inject, b_h_norm_, b_hc_inj_mlp_, kHcCount, kHcHiddenSize, T, s);

        // ---- Router / shared expert / routed experts ----
        const bool need_cpu_x = (cfg_.cpu_fallback_frac_pct > 0 || h_experts_cached_slots_ < kNumPhysicalLayers);
        cu::f32_gemv_batch(lw.router, b_x_mlp_, b_router_logits_, kNumExperts, kHiddenSize, T, s);
        for (int t = 0; t < T; ++t) {
            cu::router_softmax_topk(b_router_logits_ + static_cast<size_t>(t) * kNumExperts, kNumExperts, kNumExpertsPerTok,
                                    b_topk_idx_ + static_cast<size_t>(t) * kNumExpertsPerTok,
                                    b_topk_w_ + static_cast<size_t>(t) * kNumExpertsPerTok, s);
        }
        cudaMemcpyAsync(b_h_topk_idx_, b_topk_idx_, static_cast<size_t>(T) * kNumExpertsPerTok * sizeof(int), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(b_h_topk_w_, b_topk_w_, static_cast<size_t>(T) * kNumExpertsPerTok * sizeof(float), cudaMemcpyDeviceToHost, s);
        if (need_cpu_x) cudaMemcpyAsync(b_h_x_, b_x_mlp_, static_cast<size_t>(T) * kHiddenSize * sizeof(float), cudaMemcpyDeviceToHost, s);
        cudaEventRecord(topk_evt_, s);

        // Shared expert (batched), runs while top-k copies complete.
        cu::quantize_x_q8_batch(b_x_mlp_, kHiddenSize, T, b_xq_, b_dx_, s);
        dense_gate_up_batch_xq(lw.sh_gate, lw.sh_up, b_xq_, b_dx_, b_sh_gate_, kSharedIntermediate, kHiddenSize, T, s);
        cu::f32_gemv_batch(lw.sh_gate_w, b_x_mlp_, b_sh_sg_, 1, kHiddenSize, T, s);
        cu::quantize_x_q8_batch(b_sh_gate_, kSharedIntermediate, T, b_xq_, b_dx_, s);
        dense_gemv_batch_xq(lw.sh_down, b_xq_, b_dx_, b_moe_out_, kHiddenSize, kSharedIntermediate, T, s);
        for (int t = 0; t < T; ++t)
            cu::sigmoid_scalar_mul_f32(b_sh_sg_ + t, b_moe_out_ + static_cast<size_t>(t) * kHiddenSize, kHiddenSize, s);
        wait_event_spin(topk_evt_);

        constexpr int A = kPrefillBatchCap * kNumExpertsPerTok;
        int idx_h[A] = {};
        float idx_w[A] = {};
        uint8_t assignment_cpu[A] = {};
        int assignment_u[A];
        for (int i = 0; i < A; ++i) assignment_u[i] = -1;
        for (int i = 0; i < T * kNumExpertsPerTok; ++i) {
            idx_h[i] = b_h_topk_idx_[i];
            idx_w[i] = b_h_topk_w_[i];
        }
        int u_of[kNumExperts];
        for (int e = 0; e < kNumExperts; ++e) u_of[e] = -1;
        std::vector<int> uniq;
        std::vector<std::vector<std::pair<int, float>>> u_pairs;
        struct CpuAssign { int t; int e; float w; };
        std::vector<CpuAssign> cpu_assign;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < kNumExpertsPerTok; ++k) {
                int ai = t * kNumExpertsPerTok + k;
                int e = idx_h[ai];
                if (e < 0 || e >= kNumExperts) continue;
                bool resident = vram_lookup_[phys * kNumExperts + e] >= 0;
                bool staged = false;
                if (!resident) {
                    for (int i = 0; i < kStagingSlots; ++i) {
                        if (staging_tag_[i].first == phys && staging_tag_[i].second == e) { staged = true; break; }
                    }
                }
                bool use_cpu = false;
                if (!resident && !staged && cfg_.cpu_fallback) {
                    if (phys >= h_experts_cached_slots_) use_cpu = true;
                    else if (cfg_.cpu_fallback_frac_pct > 0) {
                        cpu_frac_rr_b_++;
                        use_cpu = static_cast<int>(cpu_frac_rr_b_ % 100u) < cfg_.cpu_fallback_frac_pct;
                    }
                }
                if (use_cpu) {
                    assignment_cpu[ai] = 1;
                    cpu_assign.push_back({t, e, idx_w[ai]});
                } else {
                    if (u_of[e] < 0) {
                        u_of[e] = static_cast<int>(uniq.size());
                        uniq.push_back(e);
                        u_pairs.emplace_back();
                    }
                    int u = u_of[e];
                    u_pairs[u].push_back({t, idx_w[ai]});
                    assignment_u[ai] = u;
                }
            }
        }

        for (size_t u = 0; u < uniq.size(); ++u) submit_ssd_read(phys, uniq[u], true);
        flush_ssd_reads(true);
        std::vector<const uint8_t*> u_ptrs(uniq.size(), nullptr);
        std::vector<uint8_t> u_res(uniq.size(), 0);
        for (size_t u = 0; u < uniq.size(); ++u) {
            bool res = false, pref = false;
            u_ptrs[u] = fetch_expert_gpu(phys, uniq[u], res, pref);
            u_res[u] = res ? 1 : 0;
        }
        const int U = static_cast<int>(uniq.size());
        int N = 0;
        for (int u = 0; u < U; ++u) {
            b_h_exp_ptrs_[u] = const_cast<uint8_t*>(u_ptrs[u]);
            b_h_csr_off_[u] = N;
            for (const auto& pr : u_pairs[u]) {
                b_h_assign_tok_[N] = pr.first;
                b_h_assign_w_[N] = pr.second;
                N++;
            }
        }
        b_h_csr_off_[U] = N;
        if (U > 0) {
            cudaMemcpyAsync(b_exp_ptrs_, b_h_exp_ptrs_, static_cast<size_t>(U) * sizeof(uint8_t*), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(b_csr_off_, b_h_csr_off_, static_cast<size_t>(U + 1) * sizeof(int), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(b_assign_tok_, b_h_assign_tok_, static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(b_assign_w_, b_h_assign_w_, static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice, s);
            cu::quantize_x_q8_batch(b_x_mlp_, kHiddenSize, T, b_xq_, b_dx_, s);
            cu::q4_g32_experts_gate_up_xq_batch(b_exp_ptrs_, b_csr_off_, b_assign_tok_, U, b_xq_, b_dx_,
                                                b_exp_inter_, kMoeIntermediate, kHiddenSize, s);
            cu::quantize_x_q8_batch(b_exp_inter_, kMoeIntermediate, N, b_int_xq_, b_int_dx_, s);
            cu::q4_g32_experts_down_xq_batch(b_exp_ptrs_, b_csr_off_, b_assign_tok_, b_assign_w_, U,
                                             b_int_xq_, b_int_dx_, b_moe_out_, kHiddenSize, kMoeIntermediate, s);
        }

        // CPU fallback experts for any assignment sent to host.
        const int ncpu = static_cast<int>(cpu_assign.size());
        if (ncpu > 0) {
            total_cpu_experts_.fetch_add(static_cast<uint64_t>(ncpu), std::memory_order_relaxed);
            // No stream sync here: b_h_x_ was copied before topk_evt_ (already waited)
            // and the CPU experts run while the GPU executes the shared/routed experts.
            std::vector<const uint8_t*> host_ptr(ncpu, nullptr);
            std::vector<int> host_req(ncpu, -1);
            if (static_cast<int>(cpu_expert_tmp_.size()) < ncpu) cpu_expert_tmp_.resize(ncpu);
            for (int c = 0; c < ncpu; ++c) {
                int e = cpu_assign[c].e;
                if (phys < h_experts_cached_slots_) {
                    host_ptr[c] = h_experts_ram_ + (static_cast<size_t>(phys) * kNumExperts + e) * exp_hdr_.expert_stride;
                } else {
                    if (cpu_expert_tmp_[c].size() < exp_hdr_.expert_stride) cpu_expert_tmp_[c].resize(exp_hdr_.expert_stride);
                    host_req[c] = ssd_reader_.request(static_cast<uint64_t>(phys) * kNumExperts + e);
                }
            }
            for (int c = 0; c < ncpu; ++c) {
                if (host_ptr[c]) continue;
                int e = cpu_assign[c].e;
                bool loaded = false;
                if (host_req[c] >= 0) {
                    if (ssd_reader_.wait(host_req[c])) {
                        std::memcpy(cpu_expert_tmp_[c].data(), ssd_reader_.data(host_req[c]), exp_hdr_.expert_stride);
                        loaded = true;
                        total_ssd_expert_reads_.fetch_add(1, std::memory_order_relaxed);
                    }
                    ssd_reader_.release(host_req[c]);
                }
                if (!loaded) {
                    bool from_ram = false;
                    load_expert_bytes_to_host(phys, e, cpu_expert_tmp_[c].data(), from_ram);
                }
                host_ptr[c] = cpu_expert_tmp_[c].data();
            }
            std::vector<float> parts(static_cast<size_t>(ncpu) * kHiddenSize, 0.0f);
            std::vector<std::thread> ths;
            ths.reserve(ncpu);
            for (int c = 0; c < ncpu; ++c) {
                const uint8_t* ep = host_ptr[c];
                float* outp = parts.data() + static_cast<size_t>(c) * kHiddenSize;
                const float* xin = b_h_x_ + static_cast<size_t>(cpu_assign[c].t) * kHiddenSize;
                float w = cpu_assign[c].w;
                ths.emplace_back([ep, xin, outp, w] { cpu_expert_forward(ep, xin, outp, w); });
            }
            for (auto& th : ths) th.join();
            std::memset(b_h_cpu_out_, 0, static_cast<size_t>(T) * kHiddenSize * sizeof(float));
            bool touched[kPrefillBatchCap] = {};
            for (int c = 0; c < ncpu; ++c) {
                int tt = cpu_assign[c].t;
                touched[tt] = true;
                float* dst = b_h_cpu_out_ + static_cast<size_t>(tt) * kHiddenSize;
                const float* src = parts.data() + static_cast<size_t>(c) * kHiddenSize;
                for (int i = 0; i < kHiddenSize; ++i) dst[i] += src[i];
            }
            cudaMemcpyAsync(b_cpu_out_, b_h_cpu_out_, static_cast<size_t>(T) * kHiddenSize * sizeof(float), cudaMemcpyHostToDevice, s);
            for (int t = 0; t < T; ++t) {
                if (!touched[t]) continue;
                cu::add_inplace_f32(b_moe_out_ + static_cast<size_t>(t) * kHiddenSize,
                                    b_cpu_out_ + static_cast<size_t>(t) * kHiddenSize, kHiddenSize, 1.0f, s);
            }
        }

        // MLP residual inject per token.
        for (int t = 0; t < T; ++t) {
            size_t th = static_cast<size_t>(t) * kHcHiddenSize;
            cu::hc_inject_residual(b_h_ + th, b_moe_out_ + static_cast<size_t>(t) * kHiddenSize,
                                   b_hc_inj_mlp_ + static_cast<size_t>(t) * kHcCount, b_h_ + th, kHcCount, kHiddenSize, s);
        }

        // Residency telemetry (per token, in order).
        uint8_t was_res_tok[A] = {};
        for (int i = 0; i < T * kNumExpertsPerTok; ++i) {
            int u = assignment_u[i];
            if (u >= 0 && u < U) was_res_tok[i] = u_res[u];
            else if (!assignment_cpu[i]) was_res_tok[i] = 0;
        }
        for (int t = 0; t < T; ++t) {
            residency_.record_activations(phys, &prev_idx[static_cast<size_t>(t) * kNumExpertsPerTok], kNumExpertsPerTok,
                &idx_h[t * kNumExpertsPerTok], kNumExpertsPerTok, &was_res_tok[t * kNumExpertsPerTok],
                true, nullptr, prev_phys[t], false);
            prev_phys[t] = phys;
            std::memcpy(&prev_idx[static_cast<size_t>(t) * kNumExpertsPerTok], &idx_h[t * kNumExpertsPerTok],
                        kNumExpertsPerTok * sizeof(int));
        }
        for (int k = 0; k < kNumExpertsPerTok; ++k) last_topk_[l][k] = idx_h[(T - 1) * kNumExpertsPerTok + k];
        last_topk_valid_[l] = 1;
    }

    // Leave the last token hidden state in d_h_ for decode / MTP / logits.
    cudaMemcpyAsync(d_h_, b_h_ + static_cast<size_t>(T - 1) * kHcHiddenSize, kHcHiddenSize * sizeof(float), cudaMemcpyDeviceToDevice, s);
    for (int i = 0; i < T; ++i) residency_.advance_step();

    if (compute_logits) {
        cu::rmsnorm_1plus_grouped(d_h_, final_hc_norm_, d_h_norm_, kHcHiddenSize, kHiddenSize, kRmsNormEps, s);
        cu::quantize_x_q8(d_h_norm_, kHcHiddenSize, d_xq_, d_xdq_, s);
        dense_gemv_silu_div_xq(final_hc_down_, d_xq_, d_xdq_, d_hc_down_, kHcLowRank, kHcHiddenSize, static_cast<float>(kHcCount), s);
        cu::quantize_x_q8(d_hc_down_, kHcLowRank, d_xq_, d_xdq_, s);
        dense_gemv_xq(final_hc_up_, d_xq_, d_xdq_, d_hc_up_, kHcHiddenSize, kHcLowRank, s);
        cu::hc_mix_input(d_h_norm_, d_hc_up_, d_x_, kHcCount, kHiddenSize, s);
        cu::q8_0_gemv(lm_head_, d_x_, d_logits_, kVocabSize, kHiddenSize, s);
    }
}

GenerateStats AgnesEngine::generate(
    const std::vector<int>& prompt_ids,
    const GenerateParams& params,
    std::function<bool(int token_id)> on_token) {
    std::lock_guard<std::mutex> lk(infer_mu_);
    GenerateStats st;
    if (!ready_.load() || prompt_ids.empty()) return st;

    total_requests_.fetch_add(1, std::memory_order_relaxed);
    uint64_t t_start = now_us();
    last_tps_.store(0.0);
    reset_conversation_state();

    int n_prompt = std::min<int>(static_cast<int>(prompt_ids.size()), cfg_.max_ctx - 2);
    st.prompt_tokens = n_prompt;
    reset_penalty_history(prompt_ids, n_prompt, params);

    // Signature of the image embeddings; the cached state is valid only for the same images.
    const uint64_t img_sig = image_embed_signature(params.extra_image_embeds);
    // Reuse a cached prompt state when the cached prompt is a prefix of this prompt.
    // Image prompts are cached too; the signature check keeps them apart. When
    // several slots match, take the longest prefix.
    int prefill_from = 0;
    bool restored = false;
    PromptStateCache* match = nullptr;
    for (auto& e : prompt_cache_) {
        if (e.state.size() < 1024 || e.image_sig != img_sig) continue;
        if (e.ids.size() > static_cast<size_t>(n_prompt)) continue;
        if (!std::equal(e.ids.begin(), e.ids.end(), prompt_ids.begin())) continue;
        if (!match || e.ids.size() > match->ids.size()) match = &e;
    }
    if (match && restore_state(match->state)) {
        prefill_from = static_cast<int>(match->ids.size());
        match->stamp = prompt_cache_tick_++;
        restored = true;
    }
    if (!restored && !sys_prefix_ids_.empty() && !sys_prefix_state_.empty() &&
        sys_prefix_ids_.size() < static_cast<size_t>(n_prompt) &&
        std::equal(sys_prefix_ids_.begin(), sys_prefix_ids_.end(), prompt_ids.begin())) {
        if (restore_state(sys_prefix_state_)) {
            prefill_from = static_cast<int>(sys_prefix_ids_.size());
        }
    }

    // 1. Prefill prompt tokens (updating KV/DeltaNet/PLE/indexer state)
    // Skip image embeddings that are already part of the restored prefix.
    int img_cursor = 0;
    if (prefill_from > 0 && !params.image_token_positions.empty()) {
        img_cursor = static_cast<int>(std::lower_bound(params.image_token_positions.begin(),
            params.image_token_positions.end(), prefill_from) - params.image_token_positions.begin());
    }
    static const bool batch_prefill_enabled = []() {
        const char* v = std::getenv("AGNES_BATCH_PREFILL");
        return !(v && v[0] == '0');
    }();
    const int prefill_chunk = std::max(1, std::min(kPrefillBatchCap, cfg_.prefill_batch_max));
    const bool batch_prefill_ok = batch_prefill_enabled && prefill_chunk >= 2 && !trace_ &&
        params.mrope_positions.empty() && params.image_token_positions.empty() && params.extra_image_embeds.empty();
    if (batch_prefill_ok && n_prompt - prefill_from >= 2) {
        int i = prefill_from;
        while (i < n_prompt) {
            int T = std::min(prefill_chunk, n_prompt - i);
            if (T < 2) {
                int p2 = (i >= 2) ? prompt_ids[i - 2] : kTokEndOfText;
                int p1 = (i >= 1) ? prompt_ids[i - 1] : kTokEndOfText;
                forward_token(p2, p1, prompt_ids[i], i, i, i, i, nullptr, i == n_prompt - 1);
                ++i;
            } else {
                prefill_batch(prompt_ids, i, T, i + T == n_prompt);
                i += T;
            }
        }
    } else {
        for (int i = prefill_from; i < n_prompt; ++i) {
            int p2 = (i >= 2) ? prompt_ids[i - 2] : kTokEndOfText;
            int p1 = (i >= 1) ? prompt_ids[i - 1] : kTokEndOfText;
            int c  = prompt_ids[i];
            int pt = i, ph = i, pw = i;
            if (i < static_cast<int>(params.mrope_positions.size())) {
                pt = params.mrope_positions[i][0];
                ph = params.mrope_positions[i][1];
                pw = params.mrope_positions[i][2];
            }
            const float* img_emb = nullptr;
            if (img_cursor < static_cast<int>(params.image_token_positions.size()) &&
                params.image_token_positions[img_cursor] == i &&
                static_cast<size_t>((img_cursor + 1) * kHiddenSize) <= params.extra_image_embeds.size()) {
                img_emb = params.extra_image_embeds.data() + static_cast<size_t>(img_cursor) * kHiddenSize;
                img_cursor++;
            }
            forward_token(p2, p1, c, i, pt, ph, pw, img_emb, i == n_prompt - 1);
        }
    }
    active_ctx_len_.store(n_prompt);
    // Keep host copy of the final prompt logits for the prefix cache snapshot
    if (prefill_from < n_prompt) {
        cudaMemcpy(h_logits_.data(), d_logits_, kVocabSize * sizeof(float), cudaMemcpyDeviceToHost);
    }

    // Snapshot prompt state so a later request with the same prefix skips prefill.
    // Skip the expensive GPU->CPU copy when we already restored an exact cache hit.
    if (n_prompt >= 8 && !(restored && prefill_from == n_prompt)) {
        PromptStateCache* slot = nullptr;
        for (auto& e : prompt_cache_) {
            if (e.image_sig == img_sig && e.ids.size() == static_cast<size_t>(n_prompt) &&
                std::equal(e.ids.begin(), e.ids.end(), prompt_ids.begin())) { slot = &e; break; }
        }
        if (!slot) {
            const int max_slots = std::max(1, cfg_.prompt_cache_slots);
            if (static_cast<int>(prompt_cache_.size()) < max_slots) {
                prompt_cache_.emplace_back();
                slot = &prompt_cache_.back();
                prompt_cache_used_.store(static_cast<int>(prompt_cache_.size()), std::memory_order_relaxed);
            } else {
                slot = &*std::min_element(prompt_cache_.begin(), prompt_cache_.end(),
                    [](const PromptStateCache& a, const PromptStateCache& b) { return a.stamp < b.stamp; });
            }
        }
        slot->ids.assign(prompt_ids.begin(), prompt_ids.begin() + n_prompt);
        slot->image_sig = img_sig;
        slot->stamp = prompt_cache_tick_++;
        snapshot_state(slot->state);
    }

    // 2. Decode loop with adaptive MTP speculative verification
    decode_phase_ = true;
    uint64_t rng = now_us() ^ 0x9E3779B97F4A7C15ULL;
    int prev2 = (n_prompt >= 2) ? prompt_ids[n_prompt - 2] : kTokEndOfText;
    int prev1 = prompt_ids[n_prompt - 1];
    int seq_pos = n_prompt;
    // First decode position in M-RoPE: one past the largest prompt coordinate
    // (text-only prompts give n_prompt; image prompts advance by the image grid).
    int decode_pos_base = n_prompt;
    if (!params.mrope_positions.empty()) {
        int mx = -1;
        size_t lim = std::min<size_t>(params.mrope_positions.size(), static_cast<size_t>(n_prompt));
        for (size_t i = 0; i < lim; ++i) {
            for (int d = 0; d < 3; ++d) mx = std::max(mx, params.mrope_positions[i][d]);
        }
        decode_pos_base = std::max(n_prompt, mx + 1);
    }
    int max_new = std::min(params.max_new_tokens, cfg_.max_ctx - n_prompt - 1);
    int pending_draft = -1;
    uint64_t t_first = 0;

    // Reasoning budget: when the prompt ends in  thinking, count generated thinking
    // tokens and force </think> after the budget expires. Reserve a quarter of
    // the reply budget (64..2048 tokens) for the final answer so a long thinking
    // loop cannot consume the whole reply. -1 leaves thinking uncapped.
    if (params.json_mode) json_grammar_.reset();
    const int answer_reserve = std::max(64, std::min(2048, max_new / 4));
    bool think_budget_active = (prompt_ids[n_prompt - 1] == kTokThinkOpen) && params.reasoning_budget >= 0 && !params.json_mode;
    int think_remaining = think_budget_active ? std::max(0, std::min(params.reasoning_budget, std::max(0, max_new - answer_reserve))) : 0;

    for (int step = 0; step < max_new; ++step) {
        uint64_t t_sample0 = now_us();
        int next_tok;
        if (think_budget_active && think_remaining <= 0) {
            next_tok = kTokThinkClose;
            think_budget_active = false;
        } else {
            next_tok = sample_token(params, rng);
            if (think_budget_active) {
                if (next_tok == kTokThinkClose) think_budget_active = false;
                else think_remaining--;
            }
        }
        if (pen_tokens_.size() >= static_cast<size_t>(kMaxPenaltyHistory)) {
            pen_tokens_.erase(pen_tokens_.begin());
        }
        pen_tokens_.push_back(next_tok);
        if (trace_) trace_ms_[6] += static_cast<double>(now_us() - t_sample0) * 1e-3;
        if (t_first == 0) {
            t_first = now_us();
            st.ttft_ms = (t_first - t_start) * 1e-3;
            last_ttft_ms_.store(st.ttft_ms);
        }

        // If we had an MTP draft from previous step, record acceptance!
        if (pending_draft >= 0) {
            mtp_gate_.record_verification(1, (next_tok == pending_draft) ? 1 : 0);
            pending_draft = -1;
        }

        st.completion_tokens++;
        total_tokens_gen_.fetch_add(1, std::memory_order_relaxed);
        // Publish live decode speed so telemetry/WebUI always shows the current value
        if (t_first > 0) {
            double decode_s_now = (now_us() - t_first) * 1e-6;
            if (decode_s_now > 0.0) {
                last_tps_.store(static_cast<double>(st.completion_tokens) / decode_s_now);
            }
        }

        bool stop = false;
        for (int sid : params.stop_token_ids) {
            if (next_tok == sid) { stop = true; st.finish_reason = "stop"; break; }
        }
        if (!stop && on_token && !on_token(next_tok)) {
            st.finish_reason = "cancelled";
            break;
        }
        if (stop || step + 1 >= max_new) {
            if (!stop) st.finish_reason = "length";
            break;
        }

        // Run adaptive MTP draft when gate says acceptance is strong
        if (has_mtp_ && mtp_gate_.next_draft_len() > 0 && params.temperature <= 0.6f) {
            pending_draft = mtp_draft_token(next_tok, seq_pos - 1);
        }

        uint64_t tf0 = now_us();
        int dec_pos = decode_pos_base + step;
        forward_token(prev2, prev1, next_tok, seq_pos, dec_pos, dec_pos, dec_pos, nullptr, true);
        if (trace_) trace_ms_[7] += static_cast<double>(now_us() - tf0) * 1e-3;
        prev2 = prev1;
        prev1 = next_tok;
        seq_pos++;
        active_ctx_len_.store(seq_pos);
    }

    decode_phase_ = false;
    uint64_t t_end = now_us();
    st.total_ms = (t_end - t_start) * 1e-3;
    double decode_s = (t_first > 0 && t_end > t_first) ? (t_end - t_first) * 1e-6 : (st.total_ms * 1e-3);
    st.tokens_per_sec = decode_s > 0.0 ? static_cast<double>(st.completion_tokens) / decode_s : 0.0;
    last_tps_.store(st.tokens_per_sec);
    if (trace_ && trace_tokens_ > 0.0) {
        double n = trace_tokens_;
        double total = 0.0;
        for (int k = 0; k < 6; ++k) total += trace_ms_[k];
        std::printf("[TRACE] prompt=%d gen=%d | attnfront=%.2f coreattn=%.2f attninj=%.2f mlpfront=%.2f router/shared=%.2f experts=%.2f | sum=%.2f ms | sample_wait=%.2f fwd_wall=%.2f cpu=%.2f ms | fetches=%.1f copies=%.1f\n",
                    n_prompt, st.completion_tokens, trace_ms_[0] / n, trace_ms_[1] / n, trace_ms_[2] / n,
                    trace_ms_[3] / n, trace_ms_[4] / n, trace_ms_[5] / n, total / n, trace_ms_[6] / n, trace_ms_[7] / n,
                    trace_ms_[8] / n, trace_misses_ / n, trace_copies_ / n);
        for (int k = 0; k < 9; ++k) trace_ms_[k] = 0.0;
        trace_tokens_ = 0.0;
        trace_copies_ = 0.0;
        trace_misses_ = 0.0;
    }
    // Persist the learned expert profile at most once per 30 s so the next start
    // can warm-start from it without paying a large JSON write on every request.
    if (st.completion_tokens > 0) {
        uint64_t now = now_us();
        if (last_profile_save_us_ == 0 || now - last_profile_save_us_ >= 30000000ULL) {
            save_profile();
            last_profile_save_us_ = now_us();
        }
    }
    return st;
}

bool AgnesEngine::prewarm_prefix(const std::vector<int>& prefix_ids) {
    if (!ready_.load() || prefix_ids.empty()) return false;
    std::lock_guard<std::mutex> lk(infer_mu_);
    reset_conversation_state();
    int n = static_cast<int>(prefix_ids.size());
    for (int i = 0; i < n; ++i) {
        int p2 = (i >= 2) ? prefix_ids[i - 2] : kTokEndOfText;
        int p1 = (i >= 1) ? prefix_ids[i - 1] : kTokEndOfText;
        forward_token(p2, p1, prefix_ids[i], i, i, i, i, nullptr, false);
    }
    cudaStreamSynchronize(compute_stream_);
    sys_prefix_ids_ = prefix_ids;
    snapshot_state(sys_prefix_state_);
    reset_conversation_state();
    return !sys_prefix_state_.empty();
}

bool AgnesEngine::save_prefix_cache(const std::string& path, std::string* err) const {
    if (sys_prefix_ids_.empty() || sys_prefix_state_.empty()) {
        if (err) *err = "no warm prefix state";
        return false;
    }
    std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { if (err) *err = "cannot open " + tmp; return false; }
    uint32_t magic = 0x47504C43u; // "CLPG"
    uint64_t n_ids = sys_prefix_ids_.size();
    uint64_t n_state = sys_prefix_state_.size();
    bool ok = std::fwrite(&magic, sizeof(magic), 1, f) == 1 &&
              std::fwrite(&n_ids, sizeof(n_ids), 1, f) == 1 &&
              std::fwrite(&n_state, sizeof(n_state), 1, f) == 1 &&
              std::fwrite(sys_prefix_ids_.data(), sizeof(int), n_ids, f) == n_ids &&
              std::fwrite(sys_prefix_state_.data(), 1, n_state, f) == n_state;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) { if (err) *err = "write failed: " + tmp; std::remove(tmp.c_str()); return false; }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { if (err) *err = "rename failed"; return false; }
    return true;
}

bool AgnesEngine::load_prefix_cache(const std::string& path, std::string* err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    uint32_t magic = 0; uint64_t n_ids = 0, n_state = 0;
    bool ok = std::fread(&magic, sizeof(magic), 1, f) == 1 && magic == 0x47504C43u &&
              std::fread(&n_ids, sizeof(n_ids), 1, f) == 1 &&
              std::fread(&n_state, sizeof(n_state), 1, f) == 1 &&
              n_ids > 0 && n_ids < (1ULL << 24) && n_state > 0 && n_state < (1ULL << 34);
    std::vector<int> ids;
    std::vector<uint8_t> state;
    if (ok && n_state != state_bytes()) {
        std::fclose(f);
        if (err) *err = "prefix cache does not match this model/context: " + path;
        return false;
    }
    if (ok) {
        ids.resize(static_cast<size_t>(n_ids));
        state.resize(static_cast<size_t>(n_state));
        ok = std::fread(ids.data(), sizeof(int), ids.size(), f) == ids.size() &&
             std::fread(state.data(), 1, state.size(), f) == state.size();
    }
    std::fclose(f);
    if (!ok) { if (err) *err = "invalid prefix cache: " + path; return false; }
    sys_prefix_ids_ = std::move(ids);
    sys_prefix_state_ = std::move(state);
    return true;
}

bool AgnesEngine::save_prompt_cache(const std::string& path, std::string* err) const {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { if (err) *err = "cannot open " + tmp; return false; }
    const uint32_t magic = 0x43504E41u; // "ANPC"
    const uint32_t version = 1;
    uint32_t count = 0;
    for (const auto& e : prompt_cache_) {
        if (!e.ids.empty() && !e.state.empty()) count++;
    }
    bool ok = std::fwrite(&magic, sizeof(magic), 1, f) == 1 &&
              std::fwrite(&version, sizeof(version), 1, f) == 1 &&
              std::fwrite(&count, sizeof(count), 1, f) == 1;
    for (const auto& e : prompt_cache_) {
        if (!ok || e.ids.empty() || e.state.empty()) continue;
        uint32_t n_ids = static_cast<uint32_t>(e.ids.size());
        uint64_t n_state = static_cast<uint64_t>(e.state.size());
        ok = std::fwrite(&e.image_sig, sizeof(e.image_sig), 1, f) == 1 &&
             std::fwrite(&n_ids, sizeof(n_ids), 1, f) == 1 &&
             std::fwrite(&n_state, sizeof(n_state), 1, f) == 1 &&
             std::fwrite(e.ids.data(), sizeof(int), n_ids, f) == n_ids &&
             std::fwrite(e.state.data(), 1, static_cast<size_t>(n_state), f) == static_cast<size_t>(n_state);
    }
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        if (err) *err = "write failed: " + tmp;
        std::remove(tmp.c_str());
        return false;
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        if (err) *err = "rename failed: " + path;
        return false;
    }
    return true;
}

bool AgnesEngine::load_prompt_cache(const std::string& path, std::string* err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    const uint32_t magic = 0x43504E41u;
    uint32_t file_magic = 0, version = 0, count = 0;
    bool ok = std::fread(&file_magic, sizeof(file_magic), 1, f) == 1 && file_magic == magic &&
              std::fread(&version, sizeof(version), 1, f) == 1 && version == 1 &&
              std::fread(&count, sizeof(count), 1, f) == 1 && count <= 64;
    const size_t want_state = state_bytes();
    std::vector<PromptStateCache> loaded;
    for (uint32_t i = 0; ok && i < count; ++i) {
        PromptStateCache e;
        uint32_t n_ids = 0;
        uint64_t n_state = 0;
        ok = std::fread(&e.image_sig, sizeof(e.image_sig), 1, f) == 1 &&
             std::fread(&n_ids, sizeof(n_ids), 1, f) == 1 &&
             std::fread(&n_state, sizeof(n_state), 1, f) == 1 &&
             n_ids > 0 && n_ids < (1u << 24) && n_state == want_state;
        if (!ok) break;
        e.ids.resize(n_ids);
        e.state.resize(static_cast<size_t>(n_state));
        ok = std::fread(e.ids.data(), sizeof(int), n_ids, f) == n_ids &&
             std::fread(e.state.data(), 1, e.state.size(), f) == e.state.size();
        if (ok) loaded.push_back(std::move(e));
    }
    std::fclose(f);
    if (!ok) { if (err) *err = "invalid prompt cache: " + path; return false; }
    const int max_slots = std::max(1, cfg_.prompt_cache_slots);
    if (static_cast<int>(loaded.size()) > max_slots) loaded.resize(static_cast<size_t>(max_slots));
    prompt_cache_ = std::move(loaded);
    prompt_cache_used_.store(static_cast<int>(prompt_cache_.size()), std::memory_order_relaxed);
    prompt_cache_tick_ = 1;
    for (auto& e : prompt_cache_) e.stamp = prompt_cache_tick_++;
    return true;
}

bool AgnesEngine::save_profile(std::string* err) {
    std::lock_guard<std::mutex> lk(profile_mu_);
    return residency_.save_profile(cfg_.profile_path, err);
}

void AgnesEngine::reset_profile() {
    residency_.reset_profile();
}

JsonValue AgnesEngine::info_json() const {
    JsonValue j = JsonValue::make_obj();
    j["model"] = JsonValue::make_str("agnes-3.1-flash");
    j["architecture"] = JsonValue::make_str("AgnesMoeForConditionalGeneration");
    j["ready"] = JsonValue::make_bool(ready_.load());
    j["gpu"] = JsonValue::make_str(gpu_name_);
    j["max_ctx"] = JsonValue::make_num(cfg_.max_ctx);
    j["logical_layers"] = JsonValue::make_num(kNumLogicalLayers);
    j["physical_layers"] = JsonValue::make_num(kNumPhysicalLayers);
    j["shared_block"] = JsonValue::make_str("layers 16-27 (3x damped passes, deduplicated 4 slots)");
    j["hybrid_attention"] = JsonValue::make_str("3x Gated DeltaNet + 1x Sparse Attention (2048 budget)");
    j["moe"] = JsonValue::make_str("Top-8 of 256 + 1 Shared Expert (Q4_G32 MSE-calibrated)");
    j["ngram"] = JsonValue::make_str("20.48B params -> Q8_NG SSD-paged + RAM LRU cache");
    j["mtp_available"] = JsonValue::make_bool(has_mtp_);
    j["vision_available"] = JsonValue::make_bool(vision_.is_ready());
    return j;
}

JsonValue AgnesEngine::telemetry_json() const {
    JsonValue j = JsonValue::make_obj();
    j["model"] = JsonValue::make_str("agnes-3.1-flash");
    j["ready"] = JsonValue::make_bool(ready_.load());
    j["tokens_per_sec"] = JsonValue::make_num(last_tps_.load());
    j["ttft_ms"] = JsonValue::make_num(last_ttft_ms_.load());
    j["active_ctx"] = JsonValue::make_num(active_ctx_len_.load());
    j["max_ctx"] = JsonValue::make_num(cfg_.max_ctx);
    j["total_tokens_generated"] = JsonValue::make_num(static_cast<double>(total_tokens_gen_.load()));
    j["total_requests"] = JsonValue::make_num(static_cast<double>(total_requests_.load()));

    // GPU VRAM
    size_t vf = 0, vt = 0;
    if (cudaMemGetInfo(&vf, &vt) != cudaSuccess) { vf = 0; vt = vram_total_bytes_; }
    JsonValue vram = JsonValue::make_obj();
    vram["used_mb"] = JsonValue::make_num(static_cast<double>(vt - vf) / (1024.0 * 1024.0));
    vram["free_mb"] = JsonValue::make_num(static_cast<double>(vf) / (1024.0 * 1024.0));
    vram["total_mb"] = JsonValue::make_num(static_cast<double>(vt) / (1024.0 * 1024.0));
    vram["dense_mb"] = JsonValue::make_num(dense_gpu_bytes_ / (1024.0 * 1024.0));
    vram["kv_state_mb"] = JsonValue::make_num(kv_state_bytes_ / (1024.0 * 1024.0));
    vram["expert_pool_mb"] = JsonValue::make_num(static_cast<double>(num_vram_cache_slots_) * exp_hdr_.expert_stride / (1024.0 * 1024.0));
    j["vram"] = std::move(vram);

    // Host RAM
    HostMemInfo hm = query_host_mem();
    JsonValue ram = JsonValue::make_obj();
    ram["used_mb"] = JsonValue::make_num(hm.used_bytes / (1024.0 * 1024.0));
    ram["available_mb"] = JsonValue::make_num(hm.available_bytes / (1024.0 * 1024.0));
    ram["total_mb"] = JsonValue::make_num(hm.total_bytes / (1024.0 * 1024.0));
    ram["expert_ram_mb"] = JsonValue::make_num(h_experts_ram_bytes_ / (1024.0 * 1024.0));
    ram["expert_ram_slots"] = JsonValue::make_num(h_experts_cached_slots_);
    ram["expert_ram_pinned"] = JsonValue::make_bool(h_experts_pinned_);
    j["ram"] = std::move(ram);

    // N-gram & SSD paging
    auto ng = ngram_.telemetry();
    JsonValue ssd = JsonValue::make_obj();
    ssd["ngram_lookups"] = JsonValue::make_num(static_cast<double>(ng.lookups));
    ssd["ngram_ram_hits"] = JsonValue::make_num(static_cast<double>(ng.ram_hits));
    ssd["ngram_ssd_reads"] = JsonValue::make_num(static_cast<double>(ng.ssd_reads));
    ssd["ngram_ssd_mb"] = JsonValue::make_num(ng.ssd_bytes_read / (1024.0 * 1024.0));
    ssd["ngram_hit_rate_pct"] = JsonValue::make_num(ng.lookups > 0 ? (100.0 * ng.ram_hits / ng.lookups) : 0.0);
    ssd["ngram_avg_read_us"] = JsonValue::make_num(ng.avg_ssd_read_us);
    ssd["expert_ssd_reads"] = JsonValue::make_num(static_cast<double>(total_ssd_expert_reads_.load()));
    ssd["expert_ram_reads"] = JsonValue::make_num(static_cast<double>(total_ram_expert_reads_.load()));
    j["ssd"] = std::move(ssd);

    // Expert residency controller
    auto rt = residency_.telemetry();
    JsonValue exp = JsonValue::make_obj();
    exp["hit_rate_pct"] = JsonValue::make_num(rt.hit_rate_pct);
    exp["cache_hits"] = JsonValue::make_num(static_cast<double>(rt.cache_hits));
    exp["cache_misses"] = JsonValue::make_num(static_cast<double>(rt.cache_misses));
    exp["resident_count"] = JsonValue::make_num(rt.resident_count);
    exp["cache_capacity"] = JsonValue::make_num(rt.cache_capacity);
    exp["evictions"] = JsonValue::make_num(static_cast<double>(rt.evictions));
    exp["prefetches_issued"] = JsonValue::make_num(static_cast<double>(rt.prefetches_issued));
    exp["prefetches_hit"] = JsonValue::make_num(static_cast<double>(rt.prefetches_hit));
    exp["pcie_stall_ms_total"] = JsonValue::make_num(rt.pcie_stall_ms_total);
    exp["pcie_stall_ms_recent"] = JsonValue::make_num(rt.pcie_stall_ms_recent);
    exp["avg_h2d_us"] = JsonValue::make_num(rt.avg_h2d_us);
    exp["total_steps"] = JsonValue::make_num(static_cast<double>(rt.total_steps));
    exp["cpu_fallback_experts"] = JsonValue::make_num(static_cast<double>(total_cpu_experts_.load()));
    exp["heatmap"] = residency_.top_experts_heatmap(6);
    j["experts"] = std::move(exp);

    // MTP speculative gating
    auto mt = mtp_gate_.telemetry(has_mtp_);
    JsonValue mtp = JsonValue::make_obj();
    mtp["available"] = JsonValue::make_bool(has_mtp_);
    mtp["mode"] = JsonValue::make_str(mt.mode);
    mtp["active"] = JsonValue::make_bool(mt.active);
    mtp["draft_len"] = JsonValue::make_num(mt.draft_len);
    mtp["acceptance_rate_pct"] = JsonValue::make_num(mt.acceptance_rate_pct);
    mtp["drafted_tokens"] = JsonValue::make_num(static_cast<double>(mt.drafted_tokens));
    mtp["accepted_tokens"] = JsonValue::make_num(static_cast<double>(mt.accepted_tokens));
    j["mtp"] = std::move(mtp);

    // Vision encoder and prompt cache state
    JsonValue vis = JsonValue::make_obj();
    vis["available"] = JsonValue::make_bool(vision_.is_ready());
    vis["loaded"] = JsonValue::make_bool(vision_.is_loaded());
    vis["weights_mb"] = JsonValue::make_num(vision_.weights_bytes() / (1024.0 * 1024.0));
    vis["cached_images"] = JsonValue::make_num(static_cast<double>(vision_.cached_images()));
    vis["images_encoded"] = JsonValue::make_num(static_cast<double>(vision_.images_encoded()));
    vis["cache_hits"] = JsonValue::make_num(static_cast<double>(vision_.image_cache_hits()));
    vis["last_encode_ms"] = JsonValue::make_num(vision_.last_encode_ms());
    j["vision"] = std::move(vis);
    JsonValue pc = JsonValue::make_obj();
    pc["slots_used"] = JsonValue::make_num(static_cast<double>(prompt_cache_used_.load(std::memory_order_relaxed)));
    pc["slots_max"] = JsonValue::make_num(cfg_.prompt_cache_slots);
    j["prompt_cache"] = std::move(pc);

    return j;
}

} // namespace agnes
