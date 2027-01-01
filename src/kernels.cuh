#pragma once

#include "quant.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

namespace agnes {
namespace cu {

void check_cuda(cudaError_t err, const char* msg);

// Vector / Matrix operations
void q8_0_gemv(const BlockQ8_0* W, const float* x, float* y, int rows, int cols, cudaStream_t s);
void q8_0_gemv_add(const BlockQ8_0* W, const float* x, float* y, int rows, int cols, float scale, cudaStream_t s);
// GEMM row epilogue: y[row] = silu(dot / div) — fuses silu_div_f32 into the down projection.
void q8_0_gemv_silu_div(const BlockQ8_0* W, const float* x, float* y, int rows, int cols, float div, cudaStream_t s);
// GEMM row epilogue: y[row] = dot * sigmoid(*gate_logit)
void q8_0_gemv_sig(const BlockQ8_0* W, const float* x, float* y, int rows, int cols, const float* gate_logit, cudaStream_t s);
// Fused gate+up -> silu(gate) * up for Q8 weights (two weight matrices, one pass over x)
void q8_0_gate_up_silu(const BlockQ8_0* W_gate, const BlockQ8_0* W_up, const float* x, float* out_inter, int inter, int cols, cudaStream_t s);

// Multiple Q8_0 GEMVs with the same input x in one launch (up to 3 matrices).
struct Q8Mat {
    const BlockQ8_0* W = nullptr;
    float* y = nullptr;
    int rows = 0;
    int cols = 0;
};
void q8_0_gemv_multi(const Q8Mat* mats, int n_mats, const float* x, cudaStream_t s);
// Fast dp4a path for Q8_0 dense weights with int8-quantized activations.
void q8_0_gemv_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, cudaStream_t s);
void q8_0_gemv_silu_div_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, float div, cudaStream_t s);
void q8_0_gemv_sig_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, const float* gate_logit, cudaStream_t s);
void q8_0_gate_up_silu2_xq(const BlockQ8_0* W_gate, const BlockQ8_0* W_up, const int8_t* xq, const float* dx, float* out_inter, int inter, int cols, cudaStream_t s);
void q8_0_gemv_multi_xq(const Q8Mat* mats, int n_mats, const int8_t* xq, const float* dx, cudaStream_t s);
// Two F32 GEMVs (same cols, same row count) in one launch.
void f32_gemv2(const float* Wa, float* ya, const float* Wb, float* yb, const float* x, int rows, int cols, cudaStream_t s);

void q4_g32_gemv(const BlockQ4_G32* W, const float* x, float* y, int rows, int cols, cudaStream_t s);
// Fast dp4a path: quantize x (per 32-block int8) once, then GEMV.
void quantize_x_q8(const float* x, int cols, int8_t* xq, float* dx, cudaStream_t s);
void q4_g32_gemv_xq(const BlockQ4_G32* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, cudaStream_t s);
void q4_g32_gemv_silu_div_xq(const BlockQ4_G32* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, float div, cudaStream_t s);
void q4_g32_gemv_sig_xq(const BlockQ4_G32* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, const float* gate_logit, cudaStream_t s);
void q4_g32_gate_up_silu2_xq(const BlockQ4_G32* W_gate, const BlockQ4_G32* W_up, const int8_t* xq, const float* dx, float* out_inter, int inter, int cols, cudaStream_t s);
void q4_g32_gemv_add(const BlockQ4_G32* W, const float* x, float* y, int rows, int cols, float scale, cudaStream_t s);
void q4_g32_gemv_silu_div(const BlockQ4_G32* W, const float* x, float* y, int rows, int cols, float div, cudaStream_t s);
void q4_g32_gemv_sig(const BlockQ4_G32* W, const float* x, float* y, int rows, int cols, const float* gate_logit, cudaStream_t s);
void q4_g32_gate_up_silu2(const BlockQ4_G32* W_gate, const BlockQ4_G32* W_up, const float* x, float* out_inter, int inter, int cols, cudaStream_t s);
struct Q4Mat {
    const BlockQ4_G32* W = nullptr;
    float* y = nullptr;
    int rows = 0;
    int cols = 0;
};
void q4_g32_gemv_multi(const Q4Mat* mats, int n_mats, const float* x, cudaStream_t s);
void q4_g32_gemv_multi_xq(const Q4Mat* mats, int n_mats, const int8_t* xq, const float* dx, cudaStream_t s);
// Fused gate+up -> silu(gate) * up in one pass (gate_up rows = 2 * inter)
void q4_g32_gate_up_silu(const BlockQ4_G32* W_gu, const float* x, float* out_inter, int inter, int cols, cudaStream_t s);
// Batched expert execution: up to 8 experts in ONE launch for gate/up and ONE launch for down.
struct ExpertTask {
    const BlockQ4_G32* gu = nullptr;
    const BlockQ4_G32* dn = nullptr;
    float w = 0.0f;
};
struct ExpertBatch {
    ExpertTask t[8];
};
void q4_g32_experts_gate_up(const ExpertTask* tasks, int n_exp, const float* x, float* inter_all, int inter, int cols, cudaStream_t s);
void q4_g32_experts_down(const ExpertTask* tasks, int n_exp, const float* inter_all, float* moe_out, int hidden, int inter, cudaStream_t s);
void q4_g32_experts_gate_up_xq(const ExpertTask* tasks, int n_exp, const int8_t* xq, const float* dx, float* inter_all, int inter, int cols, cudaStream_t s);
void q4_g32_experts_down_xq(const ExpertTask* tasks, int n_exp, const int8_t* xq, const float* dx, float* moe_out, int hidden, int inter, cudaStream_t s);

// Batched quantized GEMV for prompt blocks: T activation rows share each weight row.
// xq layout [T, cols] int8; dx layout [T, cols/32] float; y layout [T, rows] float.
void quantize_x_q8_batch(const float* x, int cols, int T, int8_t* xq, float* dx, cudaStream_t s);
void q8_0_gemv_xq_batch(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y,
                        int rows, int cols, int T, cudaStream_t s);
void q4_g32_gemv_xq_batch(const BlockQ4_G32* W, const int8_t* xq, const float* dx, float* y,
                          int rows, int cols, int T, cudaStream_t s);
// GPU self-test: batched GEMV matches the single-token path (T tokens, T <= 16).
bool self_test_batched_gemv(int T, std::string* err);
// Batched prompt helpers (T <= 8).
constexpr int kPromptBatchMax = 8;
void q4_g32_gate_up_silu2_xq_batch(const BlockQ4_G32* W_gate, const BlockQ4_G32* W_up,
    const int8_t* xq, const float* dx, float* out_inter, int inter, int cols, int T, cudaStream_t s);
void f32_gemv_batch(const float* W, const float* x, float* y, int rows, int cols, int T, cudaStream_t s);
void q4_g32_experts_gate_up_xq_batch(const uint8_t* const* exp_ptrs, const int* csr_off,
    const int* assign_tok, int n_exp, const int8_t* xq_batch, const float* dx_batch,
    float* inter_all, int inter, int cols, cudaStream_t s);
void q4_g32_experts_down_xq_batch(const uint8_t* const* exp_ptrs, const int* csr_off,
    const int* assign_tok, const float* assign_w, int n_exp, const int8_t* xq_inter,
    const float* dx_inter, float* moe_out, int hidden, int inter, cudaStream_t s);

void f32_gemv(const float* W, const float* x, float* y, int rows, int cols, cudaStream_t s);

// Norms & Hyper-connections
void rmsnorm_1plus_grouped(const float* x, const float* w, float* y, int total_dim, int group_size, float eps, cudaStream_t s);
void layernorm_f32(const float* x, const float* w, const float* b, float* y, int dim, float eps, cudaStream_t s);
void hc_mix_input(const float* h_norm, const float* up_logits, float* mixed_out, int hc_count, int hidden, cudaStream_t s);
void hc_inject_residual(const float* h_prev, const float* block_out, const float* inject_logits, float* h_out, int hc_count, int hidden, cudaStream_t s);
void silu_div_f32(float* x, int n, float div, cudaStream_t s);
void silu_mul_f32(const float* gate, const float* up, float* out, int n, cudaStream_t s);
void gelu_tanh_f32(float* x, int n, cudaStream_t s);
void add_inplace_f32(float* dst, const float* src, int n, float scale, cudaStream_t s);
void repeat_streams_f32(const float* src, float* dst, int hc_count, int hidden, cudaStream_t s);
void sigmoid_mul_gate_f32(float* out, const float* gate, int n, cudaStream_t s);
void sigmoid_scalar_mul_f32(const float* logit1, float* vec, int n, cudaStream_t s);

// PLE (layer 1)
void ple_gate_f32(const float* key_norm, const float* query_norm, const float* value, float* gated_out, int hc_count, int hidden, cudaStream_t s);
void ple_dilated_conv_step(float* conv_state, const float* gated_norm, const float* weight, float* out_add, int channels, int state_len, int kernel, int dilation, cudaStream_t s);

// Gated DeltaNet
void deltanet_conv_silu_step(float* conv_state, const float* x_new, const float* weight, float* out, int channels, int kernel, cudaStream_t s);
void deltanet_recurrence_step(
    const float* mixed_qkv,
    const float* z,
    const float* a_raw,
    const float* b_raw,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,        // [32, 128, 128] FP32
    float* out,          // [4096] FP32
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    float eps,
    cudaStream_t s);

// Sparse Global Attention (QSA)
void apply_partial_mrope(
    float* vec, int num_heads, int head_dim, int rotary_dim,
    int pos_t, int pos_h, int pos_w, float theta, cudaStream_t s);
void apply_partial_mrope_dev(
    float* vec, int num_heads, int head_dim, int rotary_dim,
    const int* d_args, float theta, cudaStream_t s);

// Fused per-head Q norm (1+w) + partial M-RoPE + gate copy for ALL heads in one launch.
// q_all points at interleaved [head, q(head_dim) | gate(head_dim)].
void q_head_norm_rope_gate(
    const float* q_all, const float* norm_w, float* q_out_all, float* gate_out_all,
    int num_heads, int head_dim, int rotary_dim,
    int pos_t, int pos_h, int pos_w, float theta, float eps, cudaStream_t s);
void q_head_norm_rope_gate_dev(
    const float* q_all, const float* norm_w, float* q_out_all, float* gate_out_all,
    int num_heads, int head_dim, int rotary_dim,
    const int* d_args, float theta, float eps, cudaStream_t s);

void kv_store_fp16(
    const float* k_f32, const float* v_f32,
    __half* k_cache, __half* v_cache,
    int pos, int num_kv_heads, int head_dim, int max_ctx, cudaStream_t s);
void kv_store_fp16_dev(
    const float* k_f32, const float* v_f32,
    __half* k_cache, __half* v_cache,
    const int* d_args, int num_kv_heads, int head_dim, int max_ctx, cudaStream_t s);

// Append current indexer raw key+rope to tail; when a group of compress_ratio (4) completes,
// mean-pool, k_layernorm, apply group-start partial M-RoPE, and store into compressed key cache.
void qsa_indexer_push_and_score(
    const float* q_ind,      // [4, 128] normed+roped
    const float* k_raw,      // [128] unnormed
    const float* k_norm_w,   // [128]
    float* tail_k,           // [4, 128]
    int* tail_pos,           // [4*3] t,h,w
    float* comp_k_cache,     // [max_groups, 128]
    float* group_scores,     // [max_groups]
    int seq_pos,
    int pos_t, int pos_h, int pos_w,
    int compress_ratio,
    int n_heads, int head_dim, int rotary_dim, float theta, float eps,
    int* out_topk_groups,    // [max_groups_budget]
    int group_budget,
    int* out_num_selected,   // [1]
    cudaStream_t s);
void qsa_indexer_push_and_score_dev(
    const float* q_ind, const float* k_raw, const float* k_norm_w,
    float* tail_k, int* tail_pos, float* comp_k_cache, float* group_scores,
    const int* d_args, int compress_ratio,
    int n_heads, int head_dim, int rotary_dim, float theta, float eps,
    int* out_topk_groups, int group_budget, int* out_num_selected, int max_groups, cudaStream_t s);

void sparse_gqa_decode_attn(
    const float* q,              // [num_q_heads, head_dim]
    const float* gate,           // [num_q_heads, head_dim]
    const __half* k_cache,       // [max_ctx, num_kv_heads, head_dim]
    const __half* v_cache,       // [max_ctx, num_kv_heads, head_dim]
    const int* selected_groups,  // [num_groups]
    const int* num_selected_ptr, // device scalar
    int seq_len,                 // total tokens including current token (pos+1)
    int compress_ratio,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int max_ctx,
    float* out,                  // [num_q_heads * head_dim]
    float* scratch,              // [num_q_heads * splits * (2 + head_dim)]
    int splits,
    cudaStream_t s);
void sparse_gqa_decode_attn_dev(
    const float* q, const float* gate, const __half* k_cache, const __half* v_cache,
    const int* selected_groups, const int* num_selected_ptr,
    const int* d_args, int compress_ratio, int num_q_heads, int num_kv_heads, int head_dim, int max_ctx,
    float* out, float* scratch, int splits, cudaStream_t s);

// Dense (full) attention fallback for short seq_len or MTP
void dense_gqa_decode_attn(
    const float* q, const float* gate,
    const __half* k_cache, const __half* v_cache,
    int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int max_ctx,
    float* out, cudaStream_t s);

// MoE router softmax + top-k normalize
void router_softmax_topk(
    const float* logits, int num_experts, int top_k,
    int* out_indices, float* out_weights, cudaStream_t s);

// Sampling helper: argmax
void argmax_f32(const float* logits, int n, int* out_idx, cudaStream_t s);

// Apply repetition/frequency/presence and DRY penalties to specific vocabulary entries.
void apply_sampling_penalties(
    float* logits, int n_vocab,
    const int* ids, const int* counts, const float* dry_pen,
    int n_entries, float repeat_penalty, float freq_penalty, float presence_penalty,
    cudaStream_t s);

// GPU-side top-k / top-p sampling. temperature<=1e-4 means greedy argmax.
// NOTE: the top-k path overwrites logits with -inf as it extracts candidates.
void sample_topk_topp(
    float* logits, int n, float temperature, int top_k, float top_p,
    float rand_u, int* out_idx, float* work_v, int* work_i, cudaStream_t s);

// Grammar masking: set logits of disallowed tokens to -inf.
void mask_logits_grammar(float* logits, const uint8_t* allowed, int n, cudaStream_t s);

} // namespace cu
} // namespace agnes
