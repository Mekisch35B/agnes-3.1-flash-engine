#include "kernels.cuh"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <cuda_fp16.h>

namespace agnes {
namespace cu {

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR at %s: %s\n", msg, cudaGetErrorString(err));
        std::abort();
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    __half hv = *reinterpret_cast<const __half*>(&h);
    return __half2float(hv);
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// ---------------------------------------------------------------------------
// Q8_0 GEMV (1 warp per output row, 4 warps/block)
// Uses float4 activation loads and 4-element unrolling per 32-value block.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float q8_block_dot(const BlockQ8_0& blk, const float* xb) {
    float d = fp16_bits_to_f32(blk.d);
    const float4* x4 = reinterpret_cast<const float4*>(xb);
    float bsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float4 xv = x4[i];
        const int8_t* q = &blk.qs[4 * i];
        bsum += static_cast<float>(q[0]) * xv.x;
        bsum += static_cast<float>(q[1]) * xv.y;
        bsum += static_cast<float>(q[2]) * xv.z;
        bsum += static_cast<float>(q[3]) * xv.w;
    }
    return d * bsum;
}

// One 32-bit word of 4 signed int8 values dotted with 4 floats.
__device__ __forceinline__ float dot4_q8_word(uint32_t w, const float* xp) {
    float s = 0.0f;
    s += static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * xp[0];
    s += static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * xp[1];
    s += static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * xp[2];
    s += static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * xp[3];
    return s;
}

// Row dot for a Q8 row: one lane per block, keeping block bytes contiguous per lane
// (best L1 cache-line reuse measured on SM89).
__device__ __forceinline__ float q8_row_dot(const BlockQ8_0* __restrict__ wrow, int nb,
                                            int lane, const float* __restrict__ x) {
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) acc += q8_block_dot(wrow[b], x + b * 32);
    return acc;
}

__global__ void k_q8_0_gemv(
    const BlockQ8_0* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int nb_per_row, int add_mode, float scale, const float* __restrict__ gate_logit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const BlockQ8_0* wrow = W + static_cast<size_t>(row) * nb_per_row;
    float acc = q8_row_dot(wrow, nb_per_row, lane, x);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (add_mode == 1) y[row] += acc * scale;
        else if (add_mode == 2) y[row] = silu_f(acc / scale);
        else if (add_mode == 3) y[row] = acc * sigmoid_f(*gate_logit);
        else y[row] = acc;
    }
}

void q8_0_gemv(const BlockQ8_0* W, const float* x, float* y, int rows, int cols, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q8_0_gemv<<<blocks, 128, 0, s>>>(W, x, y, rows, cols / 32, 0, 1.0f, nullptr);
}

void q8_0_gemv_add(const BlockQ8_0* W, const float* x, float* y, int rows, int cols, float scale, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q8_0_gemv<<<blocks, 128, 0, s>>>(W, x, y, rows, cols / 32, 1, scale, nullptr);
}

void q8_0_gemv_silu_div(const BlockQ8_0* W, const float* x, float* y, int rows, int cols, float div, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q8_0_gemv<<<blocks, 128, 0, s>>>(W, x, y, rows, cols / 32, 2, div, nullptr);
}

void q8_0_gemv_sig(const BlockQ8_0* W, const float* x, float* y, int rows, int cols, const float* gate_logit, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q8_0_gemv<<<blocks, 128, 0, s>>>(W, x, y, rows, cols / 32, 3, 1.0f, gate_logit);
}

// Fused Q8 gate+up -> silu(gate) * up in one launch.
__global__ void k_q8_gate_up_silu(
    const BlockQ8_0* __restrict__ W_gate,
    const BlockQ8_0* __restrict__ W_up,
    const float* __restrict__ x,
    float* __restrict__ out_inter,
    int inter, int nb_per_row) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= inter) return;
    const BlockQ8_0* g_row = W_gate + static_cast<size_t>(row) * nb_per_row;
    const BlockQ8_0* u_row = W_up + static_cast<size_t>(row) * nb_per_row;
    float g_acc = q8_row_dot(g_row, nb_per_row, lane, x);
    float u_acc = q8_row_dot(u_row, nb_per_row, lane, x);
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) out_inter[row] = silu_f(g_acc) * u_acc;
}

void q8_0_gate_up_silu(const BlockQ8_0* W_gate, const BlockQ8_0* W_up, const float* x, float* out_inter, int inter, int cols, cudaStream_t s) {
    int blocks = (inter + 3) / 4;
    k_q8_gate_up_silu<<<blocks, 128, 0, s>>>(W_gate, W_up, x, out_inter, inter, cols / 32);
}

// 2-3 Q8 GEMVs sharing the same x in a single launch.
__global__ void k_q8_multi(
    const BlockQ8_0* __restrict__ W0, float* __restrict__ y0, int r0, int nb0,
    const BlockQ8_0* __restrict__ W1, float* __restrict__ y1, int r1, int nb1,
    const BlockQ8_0* __restrict__ W2, float* __restrict__ y2, int r2, int nb2,
    int total_rows, const float* __restrict__ x) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gr = blockIdx.x * 4 + warp_id;
    if (gr >= total_rows) return;
    const BlockQ8_0* W; float* y; int row, nb;
    if (gr < r0) { W = W0; y = y0; row = gr; nb = nb0; }
    else if (gr < r0 + r1) { W = W1; y = y1; row = gr - r0; nb = nb1; }
    else { W = W2; y = y2; row = gr - r0 - r1; nb = nb2; }
    const BlockQ8_0* wrow = W + static_cast<size_t>(row) * nb;
    float acc = q8_row_dot(wrow, nb, lane, x);
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

void q8_0_gemv_multi(const Q8Mat* mats, int n_mats, const float* x, cudaStream_t s) {
    Q8Mat m[3];
    for (int i = 0; i < 3; ++i) {
        m[i] = (i < n_mats) ? mats[i] : Q8Mat{};
    }
    int total = m[0].rows + m[1].rows + m[2].rows;
    int blocks = (total + 3) / 4;
    k_q8_multi<<<blocks, 128, 0, s>>>(
        m[0].W, m[0].y, m[0].rows, m[0].cols / 32,
        m[1].W, m[1].y, m[1].rows, m[1].cols / 32,
        m[2].W, m[2].y, m[2].rows, m[2].cols / 32,
        total, x);
}

// ---------------------------------------------------------------------------
// Q4_G32 GEMV (1 warp per output row, 4 warps/block)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float q4_block_dot(const BlockQ4_G32& blk, const float* xb) {
    float d = fp16_bits_to_f32(blk.d);
    float bsum = 0.0f;
    const float4* x4 = reinterpret_cast<const float4*>(xb);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t b0 = blk.qs[2 * i];
        uint8_t b1 = blk.qs[2 * i + 1];
        float4 xv = x4[i];
        bsum += static_cast<float>(static_cast<int>(b0 & 0x0F) - 8) * xv.x;
        bsum += static_cast<float>(static_cast<int>(b0 >> 4) - 8) * xv.y;
        bsum += static_cast<float>(static_cast<int>(b1 & 0x0F) - 8) * xv.z;
        bsum += static_cast<float>(static_cast<int>(b1 >> 4) - 8) * xv.w;
    }
    return d * bsum;
}

// 8 packed 4-bit values in one uint32, offset-by-8, dotted with 8 floats.
__device__ __forceinline__ float dot8_q4_word(uint32_t w, const float* xp) {
    float s = 0.0f;
    s += static_cast<float>(static_cast<int>(w & 0x0Fu) - 8) * xp[0];
    s += static_cast<float>(static_cast<int>((w >> 4) & 0x0Fu) - 8) * xp[1];
    s += static_cast<float>(static_cast<int>((w >> 8) & 0x0Fu) - 8) * xp[2];
    s += static_cast<float>(static_cast<int>((w >> 12) & 0x0Fu) - 8) * xp[3];
    s += static_cast<float>(static_cast<int>((w >> 16) & 0x0Fu) - 8) * xp[4];
    s += static_cast<float>(static_cast<int>((w >> 20) & 0x0Fu) - 8) * xp[5];
    s += static_cast<float>(static_cast<int>((w >> 24) & 0x0Fu) - 8) * xp[6];
    s += static_cast<float>(static_cast<int>((w >> 28) & 0x0Fu) - 8) * xp[7];
    return s;
}

// 4 packed 4-bit values in the low 16 bits of a word, offset-by-8, dotted with 4 floats.
__device__ __forceinline__ float dot4_q4_half(uint32_t h, const float* xp) {
    float s = 0.0f;
    s += static_cast<float>(static_cast<int>(h & 0x0Fu) - 8) * xp[0];
    s += static_cast<float>(static_cast<int>((h >> 4) & 0x0Fu) - 8) * xp[1];
    s += static_cast<float>(static_cast<int>((h >> 8) & 0x0Fu) - 8) * xp[2];
    s += static_cast<float>(static_cast<int>((h >> 12) & 0x0Fu) - 8) * xp[3];
    return s;
}

__device__ __forceinline__ float q4_row_dot(const BlockQ4_G32* __restrict__ wrow, int nb,
                                            int lane, const float* __restrict__ x) {
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) acc += q4_block_dot(wrow[b], x + b * 32);
    return acc;
}

__global__ void k_q4_g32_gemv(
    const BlockQ4_G32* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int nb_per_row, int add_mode, float scale, const float* __restrict__ gate_logit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const BlockQ4_G32* wrow = W + static_cast<size_t>(row) * nb_per_row;
    float acc = q4_row_dot(wrow, nb_per_row, lane, x);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (add_mode == 1) y[row] += acc * scale;
        else if (add_mode == 2) y[row] = silu_f(acc / scale);
        else if (add_mode == 3) y[row] = acc * sigmoid_f(*gate_logit);
        else y[row] = acc;
    }
}

void q4_g32_gemv(const BlockQ4_G32* W, const float* x, float* y, int rows, int cols, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q4_g32_gemv<<<blocks, 128, 0, s>>>(W, x, y, rows, cols / 32, 0, 1.0f, nullptr);
}

void q4_g32_gemv_add(const BlockQ4_G32* W, const float* x, float* y, int rows, int cols, float scale, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q4_g32_gemv<<<blocks, 128, 0, s>>>(W, x, y, rows, cols / 32, 1, scale, nullptr);
}

void q4_g32_gemv_silu_div(const BlockQ4_G32* W, const float* x, float* y, int rows, int cols, float div, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q4_g32_gemv<<<blocks, 128, 0, s>>>(W, x, y, rows, cols / 32, 2, div, nullptr);
}

void q4_g32_gemv_sig(const BlockQ4_G32* W, const float* x, float* y, int rows, int cols, const float* gate_logit, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q4_g32_gemv<<<blocks, 128, 0, s>>>(W, x, y, rows, cols / 32, 3, 1.0f, gate_logit);
}

// ---------------------------------------------------------------------------
// Q8_0 x int8-activation dp4a GEMV (pre-quantized activation blocks)
// Same instruction count as the Q4 path, twice the weight bytes, no Q4 loss.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float q8_dp4a_block(const BlockQ8_0& blk, const int8_t* __restrict__ xq, const float* __restrict__ dx, int b) {
    const uint32_t* xw = reinterpret_cast<const uint32_t*>(xq + b * 32);
    const uint8_t* q = reinterpret_cast<const uint8_t*>(blk.qs);
    int ia = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        // qs starts 2 bytes into the 34-byte block: load aligned 16-bit halves.
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(q + 4 * i);
        uint32_t w = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);
        ia = __dp4a(static_cast<int>(w), static_cast<int>(xw[i]), ia);
    }
    return static_cast<float>(ia) * dx[b] * fp16_bits_to_f32(blk.d);
}

__global__ void k_q8_dp4a_gemv(
    const BlockQ8_0* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx,
    float* __restrict__ y,
    int rows, int nb_per_row, int add_mode, float scale, const float* __restrict__ gate_logit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ8_0* wrow = W + static_cast<size_t>(row) * nb_per_row;
    float acc = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) acc += q8_dp4a_block(wrow[b], xq, dx, b);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (add_mode == 1) y[row] += acc * scale;
        else if (add_mode == 2) y[row] = silu_f(acc / scale);
        else if (add_mode == 3) y[row] = acc * sigmoid_f(*gate_logit);
        else y[row] = acc;
    }
}

void q8_0_gemv_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q8_dp4a_gemv<<<blocks, 128, 0, s>>>(W, xq, dx, y, rows, cols / 32, 0, 1.0f, nullptr);
}

void q8_0_gemv_silu_div_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, float div, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q8_dp4a_gemv<<<blocks, 128, 0, s>>>(W, xq, dx, y, rows, cols / 32, 2, div, nullptr);
}

void q8_0_gemv_sig_xq(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, const float* gate_logit, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q8_dp4a_gemv<<<blocks, 128, 0, s>>>(W, xq, dx, y, rows, cols / 32, 3, 1.0f, gate_logit);
}

__global__ void k_q8_dp4a_gate_up2(
    const BlockQ8_0* __restrict__ W_gate,
    const BlockQ8_0* __restrict__ W_up,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx,
    float* __restrict__ out_inter,
    int inter, int nb_per_row) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= inter) return;
    const BlockQ8_0* g_row = W_gate + static_cast<size_t>(row) * nb_per_row;
    const BlockQ8_0* u_row = W_up + static_cast<size_t>(row) * nb_per_row;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        g_acc += q8_dp4a_block(g_row[b], xq, dx, b);
        u_acc += q8_dp4a_block(u_row[b], xq, dx, b);
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) out_inter[row] = silu_f(g_acc) * u_acc;
}

void q8_0_gate_up_silu2_xq(const BlockQ8_0* W_gate, const BlockQ8_0* W_up, const int8_t* xq, const float* dx, float* out_inter, int inter, int cols, cudaStream_t s) {
    int blocks = (inter + 3) / 4;
    k_q8_dp4a_gate_up2<<<blocks, 128, 0, s>>>(W_gate, W_up, xq, dx, out_inter, inter, cols / 32);
}

__global__ void k_q8_dp4a_multi(
    const BlockQ8_0* __restrict__ W0, float* __restrict__ y0, int r0, int nb0,
    const BlockQ8_0* __restrict__ W1, float* __restrict__ y1, int r1, int nb1,
    const BlockQ8_0* __restrict__ W2, float* __restrict__ y2, int r2, int nb2,
    int total_rows, const int8_t* __restrict__ xq, const float* __restrict__ dx) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gr = blockIdx.x * 4 + warp_id;
    if (gr >= total_rows) return;
    const BlockQ8_0* W; float* y; int row, nb;
    if (gr < r0) { W = W0; y = y0; row = gr; nb = nb0; }
    else if (gr < r0 + r1) { W = W1; y = y1; row = gr - r0; nb = nb1; }
    else { W = W2; y = y2; row = gr - r0 - r1; nb = nb2; }
    const BlockQ8_0* wrow = W + static_cast<size_t>(row) * nb;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) acc += q8_dp4a_block(wrow[b], xq, dx, b);
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

void q8_0_gemv_multi_xq(const Q8Mat* mats, int n_mats, const int8_t* xq, const float* dx, cudaStream_t s) {
    Q8Mat m[3];
    for (int i = 0; i < 3; ++i) m[i] = (i < n_mats) ? mats[i] : Q8Mat{};
    int total = m[0].rows + m[1].rows + m[2].rows;
    int blocks = (total + 3) / 4;
    k_q8_dp4a_multi<<<blocks, 128, 0, s>>>(
        m[0].W, m[0].y, m[0].rows, m[0].cols / 32,
        m[1].W, m[1].y, m[1].rows, m[1].cols / 32,
        m[2].W, m[2].y, m[2].rows, m[2].cols / 32,
        total, xq, dx);
}

// ---------------------------------------------------------------------------
// Q4_G32 x int8-activation dp4a GEMV (pre-quantized activation blocks)
// ---------------------------------------------------------------------------
__global__ void k_xquant(const float* __restrict__ x, int nb, int8_t* __restrict__ xq, float* __restrict__ dx) {
    int b = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (b >= nb) return;
    float v = x[b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, o));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float d = amax / 127.0f;
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    xq[b * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) dx[b] = d;
}

void quantize_x_q8(const float* x, int cols, int8_t* xq, float* dx, cudaStream_t s) {
    k_xquant<<<cols / 32, 32, 0, s>>>(x, cols / 32, xq, dx);
}

__device__ __forceinline__ uint32_t q4_pack_signed_pair(uint8_t b0, uint8_t b1) {
    uint32_t p = static_cast<uint32_t>(b0 & 15) | (static_cast<uint32_t>(b0 >> 4) << 8) |
                 (static_cast<uint32_t>(b1 & 15) << 16) | (static_cast<uint32_t>(b1 >> 4) << 24);
    return __vsubss4(p, 0x08080808u);
}

__device__ __forceinline__ float q4_dp4a_block(const BlockQ4_G32& blk, const int8_t* __restrict__ xq, const float* __restrict__ dx, int b) {
    const uint32_t* xw = reinterpret_cast<const uint32_t*>(xq + b * 32);
    const uint8_t* q = blk.qs;
    int ia = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t pw = q4_pack_signed_pair(q[2 * i], q[2 * i + 1]);
        ia = __dp4a(static_cast<int>(pw), static_cast<int>(xw[i]), ia);
    }
    return static_cast<float>(ia) * dx[b] * fp16_bits_to_f32(blk.d);
}

__global__ void k_q4_dp4a_gemv(
    const BlockQ4_G32* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx,
    float* __restrict__ y,
    int rows, int nb_per_row, int add_mode, float scale, const float* __restrict__ gate_logit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ4_G32* wrow = W + static_cast<size_t>(row) * nb_per_row;
    float acc = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) acc += q4_dp4a_block(wrow[b], xq, dx, b);
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (add_mode == 1) y[row] += acc * scale;
        else if (add_mode == 2) y[row] = silu_f(acc / scale);
        else if (add_mode == 3) y[row] = acc * sigmoid_f(*gate_logit);
        else y[row] = acc;
    }
}

void q4_g32_gemv_xq(const BlockQ4_G32* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q4_dp4a_gemv<<<blocks, 128, 0, s>>>(W, xq, dx, y, rows, cols / 32, 0, 1.0f, nullptr);
}

void q4_g32_gemv_silu_div_xq(const BlockQ4_G32* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, float div, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q4_dp4a_gemv<<<blocks, 128, 0, s>>>(W, xq, dx, y, rows, cols / 32, 2, div, nullptr);
}

void q4_g32_gemv_sig_xq(const BlockQ4_G32* W, const int8_t* xq, const float* dx, float* y, int rows, int cols, const float* gate_logit, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_q4_dp4a_gemv<<<blocks, 128, 0, s>>>(W, xq, dx, y, rows, cols / 32, 3, 1.0f, gate_logit);
}

__global__ void k_q4_dp4a_gate_up2(
    const BlockQ4_G32* __restrict__ W_gate,
    const BlockQ4_G32* __restrict__ W_up,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx,
    float* __restrict__ out_inter,
    int inter, int nb_per_row) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= inter) return;
    const BlockQ4_G32* g_row = W_gate + static_cast<size_t>(row) * nb_per_row;
    const BlockQ4_G32* u_row = W_up + static_cast<size_t>(row) * nb_per_row;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(xq + b * 32);
        float xd = dx[b];
        const uint8_t* qg = g_row[b].qs;
        const uint8_t* qu = u_row[b].qs;
        int ga = 0, ua = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int xwv = static_cast<int>(xw[i]);
            ga = __dp4a(static_cast<int>(q4_pack_signed_pair(qg[2 * i], qg[2 * i + 1])), xwv, ga);
            ua = __dp4a(static_cast<int>(q4_pack_signed_pair(qu[2 * i], qu[2 * i + 1])), xwv, ua);
        }
        g_acc += static_cast<float>(ga) * xd * fp16_bits_to_f32(g_row[b].d);
        u_acc += static_cast<float>(ua) * xd * fp16_bits_to_f32(u_row[b].d);
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) out_inter[row] = silu_f(g_acc) * u_acc;
}

void q4_g32_gate_up_silu2_xq(const BlockQ4_G32* W_gate, const BlockQ4_G32* W_up, const int8_t* xq, const float* dx, float* out_inter, int inter, int cols, cudaStream_t s) {
    int blocks = (inter + 3) / 4;
    k_q4_dp4a_gate_up2<<<blocks, 128, 0, s>>>(W_gate, W_up, xq, dx, out_inter, inter, cols / 32);
}

__global__ void k_q4_dp4a_multi(
    const BlockQ4_G32* __restrict__ W0, float* __restrict__ y0, int r0, int nb0,
    const BlockQ4_G32* __restrict__ W1, float* __restrict__ y1, int r1, int nb1,
    const BlockQ4_G32* __restrict__ W2, float* __restrict__ y2, int r2, int nb2,
    int total_rows, const int8_t* __restrict__ xq, const float* __restrict__ dx) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gr = blockIdx.x * 4 + warp_id;
    if (gr >= total_rows) return;
    const BlockQ4_G32* W; float* y; int row, nb;
    if (gr < r0) { W = W0; y = y0; row = gr; nb = nb0; }
    else if (gr < r0 + r1) { W = W1; y = y1; row = gr - r0; nb = nb1; }
    else { W = W2; y = y2; row = gr - r0 - r1; nb = nb2; }
    const BlockQ4_G32* wrow = W + static_cast<size_t>(row) * nb;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) acc += q4_dp4a_block(wrow[b], xq, dx, b);
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Batched dp4a expert kernels (Q4_G32 weights x int8 activation blocks).
__global__ void k_q4_dp4a_experts_gate_up(
    ExpertBatch batch, int n_exp,
    const int8_t* __restrict__ xq, const float* __restrict__ dx,
    float* __restrict__ inter_all, int inter, int nb) {
    int per_exp = (inter + 3) / 4;
    int e = blockIdx.x / per_exp;
    if (e >= n_exp) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x % per_exp) * 4 + warp_id;
    if (row >= inter) return;
    const BlockQ4_G32* W_gu = batch.t[e].gu;
    const BlockQ4_G32* g_row = W_gu + static_cast<size_t>(row) * nb;
    const BlockQ4_G32* u_row = W_gu + static_cast<size_t>(row + inter) * nb;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        g_acc += q4_dp4a_block(g_row[b], xq, dx, b);
        u_acc += q4_dp4a_block(u_row[b], xq, dx, b);
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) inter_all[e * inter + row] = silu_f(g_acc) * u_acc;
}

void q4_g32_experts_gate_up_xq(const ExpertTask* tasks, int n_exp, const int8_t* xq, const float* dx,
                               float* inter_all, int inter, int cols, cudaStream_t s) {
    ExpertBatch b{};
    for (int i = 0; i < n_exp && i < 8; ++i) b.t[i] = tasks[i];
    int per_exp = (inter + 3) / 4;
    k_q4_dp4a_experts_gate_up<<<n_exp * per_exp, 128, 0, s>>>(b, n_exp, xq, dx, inter_all, inter, cols / 32);
}

__global__ void k_q4_dp4a_experts_down(
    ExpertBatch batch, int n_exp,
    const int8_t* __restrict__ xq, const float* __restrict__ dx,
    float* __restrict__ moe_out, int hidden, int inter, int nb_mid) {
    int per_exp = (hidden + 15) / 16;
    int e = blockIdx.x / per_exp;
    if (e >= n_exp) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub = lane >> 3;
    int slane = lane & 7;
    int row = (blockIdx.x % per_exp) * 16 + warp_id * 4 + sub;
    if (row >= hidden) return;
    const BlockQ4_G32* dn = batch.t[e].dn + static_cast<size_t>(row) * nb_mid;
    int base = e * nb_mid;
    float acc = 0.0f;
    for (int b = slane; b < nb_mid; b += 8) acc += q4_dp4a_block(dn[b], xq, dx, base + b);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 8);
    if (slane == 0 && acc != 0.0f) atomicAdd(&moe_out[row], acc * batch.t[e].w);
}

void q4_g32_experts_down_xq(const ExpertTask* tasks, int n_exp, const int8_t* xq, const float* dx,
                            float* moe_out, int hidden, int inter, cudaStream_t s) {
    ExpertBatch b{};
    for (int i = 0; i < n_exp && i < 8; ++i) b.t[i] = tasks[i];
    int per_exp = (hidden + 15) / 16;
    k_q4_dp4a_experts_down<<<n_exp * per_exp, 128, 0, s>>>(b, n_exp, xq, dx, moe_out, hidden, inter, inter / 32);
}

void q4_g32_gemv_multi_xq(const Q4Mat* mats, int n_mats, const int8_t* xq, const float* dx, cudaStream_t s) {
    Q4Mat m[3];
    for (int i = 0; i < 3; ++i) m[i] = (i < n_mats) ? mats[i] : Q4Mat{};
    int total = m[0].rows + m[1].rows + m[2].rows;
    int blocks = (total + 3) / 4;
    k_q4_dp4a_multi<<<blocks, 128, 0, s>>>(
        m[0].W, m[0].y, m[0].rows, m[0].cols / 32,
        m[1].W, m[1].y, m[1].rows, m[1].cols / 32,
        m[2].W, m[2].y, m[2].rows, m[2].cols / 32,
        total, xq, dx);
}

// Fused Q4 gate+up -> silu(gate) * up in one launch (two separate weight matrices).
__global__ void k_q4_gate_up_silu2(
    const BlockQ4_G32* __restrict__ W_gate,
    const BlockQ4_G32* __restrict__ W_up,
    const float* __restrict__ x,
    float* __restrict__ out_inter,
    int inter, int nb_per_row) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= inter) return;
    const BlockQ4_G32* g_row = W_gate + static_cast<size_t>(row) * nb_per_row;
    const BlockQ4_G32* u_row = W_up + static_cast<size_t>(row) * nb_per_row;
    float g_acc = q4_row_dot(g_row, nb_per_row, lane, x);
    float u_acc = q4_row_dot(u_row, nb_per_row, lane, x);
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) out_inter[row] = silu_f(g_acc) * u_acc;
}

void q4_g32_gate_up_silu2(const BlockQ4_G32* W_gate, const BlockQ4_G32* W_up, const float* x, float* out_inter, int inter, int cols, cudaStream_t s) {
    int blocks = (inter + 3) / 4;
    k_q4_gate_up_silu2<<<blocks, 128, 0, s>>>(W_gate, W_up, x, out_inter, inter, cols / 32);
}

// 2-3 Q4 GEMVs sharing the same x in a single launch.
__global__ void k_q4_multi(
    const BlockQ4_G32* __restrict__ W0, float* __restrict__ y0, int r0, int nb0,
    const BlockQ4_G32* __restrict__ W1, float* __restrict__ y1, int r1, int nb1,
    const BlockQ4_G32* __restrict__ W2, float* __restrict__ y2, int r2, int nb2,
    int total_rows, const float* __restrict__ x) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gr = blockIdx.x * 4 + warp_id;
    if (gr >= total_rows) return;
    const BlockQ4_G32* W; float* y; int row, nb;
    if (gr < r0) { W = W0; y = y0; row = gr; nb = nb0; }
    else if (gr < r0 + r1) { W = W1; y = y1; row = gr - r0; nb = nb1; }
    else { W = W2; y = y2; row = gr - r0 - r1; nb = nb2; }
    const BlockQ4_G32* wrow = W + static_cast<size_t>(row) * nb;
    float acc = q4_row_dot(wrow, nb, lane, x);
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

void q4_g32_gemv_multi(const Q4Mat* mats, int n_mats, const float* x, cudaStream_t s) {
    Q4Mat m[3];
    for (int i = 0; i < 3; ++i) m[i] = (i < n_mats) ? mats[i] : Q4Mat{};
    int total = m[0].rows + m[1].rows + m[2].rows;
    int blocks = (total + 3) / 4;
    k_q4_multi<<<blocks, 128, 0, s>>>(
        m[0].W, m[0].y, m[0].rows, m[0].cols / 32,
        m[1].W, m[1].y, m[1].rows, m[1].cols / 32,
        m[2].W, m[2].y, m[2].rows, m[2].cols / 32,
        total, x);
}

// Fused gate_up SwiGLU: reads x once per warp pair!
__global__ void k_q4_g32_gate_up_silu(
    const BlockQ4_G32* __restrict__ W_gu,
    const float* __restrict__ x,
    float* __restrict__ out_inter,
    int inter, int nb_per_row) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= inter) return;

    const BlockQ4_G32* g_row = W_gu + static_cast<size_t>(row) * nb_per_row;
    const BlockQ4_G32* u_row = W_gu + static_cast<size_t>(row + inter) * nb_per_row;
    float g_acc = q4_row_dot(g_row, nb_per_row, lane, x);
    float u_acc = q4_row_dot(u_row, nb_per_row, lane, x);
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        out_inter[row] = silu_f(g_acc) * u_acc;
    }
}

void q4_g32_gate_up_silu(const BlockQ4_G32* W_gu, const float* x, float* out_inter, int inter, int cols, cudaStream_t s) {
    int blocks = (inter + 3) / 4;
    k_q4_g32_gate_up_silu<<<blocks, 128, 0, s>>>(W_gu, x, out_inter, inter, cols / 32);
}

// Batched experts: one launch computes gate/up for all selected experts.
__global__ void k_q4_experts_gate_up(
    ExpertBatch batch, int n_exp,
    const float* __restrict__ x,
    float* __restrict__ inter_all,
    int inter, int nb) {
    int per_exp = (inter + 3) / 4;
    int e = blockIdx.x / per_exp;
    if (e >= n_exp) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x % per_exp) * 4 + warp_id;
    if (row >= inter) return;
    const BlockQ4_G32* W_gu = batch.t[e].gu;
    const BlockQ4_G32* g_row = W_gu + static_cast<size_t>(row) * nb;
    const BlockQ4_G32* u_row = W_gu + static_cast<size_t>(row + inter) * nb;
    float g_acc = q4_row_dot(g_row, nb, lane, x);
    float u_acc = q4_row_dot(u_row, nb, lane, x);
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) inter_all[e * inter + row] = silu_f(g_acc) * u_acc;
}

__global__ void k_q4_experts_down(
    ExpertBatch batch, int n_exp,
    const float* __restrict__ inter_all,
    float* __restrict__ moe_out,
    int hidden, int inter, int nb_mid) {
    // Four rows per warp (8 lanes per row), each lane loads one aligned block pair.
    int per_exp = (hidden + 15) / 16;
    int e = blockIdx.x / per_exp;
    if (e >= n_exp) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub = lane >> 3;          // 0..3 row within warp
    int slane = lane & 7;         // 0..7 pair index
    int row = (blockIdx.x % per_exp) * 16 + warp_id * 4 + sub;
    if (row >= hidden) return;
    const BlockQ4_G32* dn = batch.t[e].dn + static_cast<size_t>(row) * nb_mid;
    const float* xb0 = inter_all + e * inter;
    float acc = 0.0f;
    for (int b = slane; b < nb_mid; b += 8) acc += q4_block_dot(dn[b], xb0 + b * 32);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 8);
    if (slane == 0 && acc != 0.0f) atomicAdd(&moe_out[row], acc * batch.t[e].w);
}

void q4_g32_experts_gate_up(const ExpertTask* tasks, int n_exp, const float* x, float* inter_all, int inter, int cols, cudaStream_t s) {
    if (n_exp <= 0) return;
    if (n_exp > 8) n_exp = 8;
    ExpertBatch b{};
    for (int i = 0; i < n_exp; ++i) b.t[i] = tasks[i];
    int blocks = n_exp * ((inter + 3) / 4);
    k_q4_experts_gate_up<<<blocks, 128, 0, s>>>(b, n_exp, x, inter_all, inter, cols / 32);
}

void q4_g32_experts_down(const ExpertTask* tasks, int n_exp, const float* inter_all, float* moe_out, int hidden, int inter, cudaStream_t s) {
    if (n_exp <= 0) return;
    if (n_exp > 8) n_exp = 8;
    ExpertBatch b{};
    for (int i = 0; i < n_exp; ++i) b.t[i] = tasks[i];
    int blocks = n_exp * ((hidden + 15) / 16);
    k_q4_experts_down<<<blocks, 128, 0, s>>>(b, n_exp, inter_all, moe_out, hidden, inter, inter / 32);
}

// ---------------------------------------------------------------------------
// F32 GEMV
// ---------------------------------------------------------------------------
__global__ void k_f32_gemv(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;
    const float* wrow = W + static_cast<size_t>(row) * cols;
    float acc = 0.0f;
    int i = lane * 4;
    for (; i + 3 < cols; i += 128) {
        float4 wv = *reinterpret_cast<const float4*>(wrow + i);
        float4 xv = *reinterpret_cast<const float4*>(x + i);
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    for (int j = i; j < cols; ++j) acc += wrow[j] * x[j];
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

void f32_gemv(const float* W, const float* x, float* y, int rows, int cols, cudaStream_t s) {
    int blocks = (rows + 3) / 4;
    k_f32_gemv<<<blocks, 128, 0, s>>>(W, x, y, rows, cols);
}

__global__ void k_f32_gemv2(const float* __restrict__ Wa, float* __restrict__ ya,
                            const float* __restrict__ Wb, float* __restrict__ yb,
                            int rows, int cols, const float* __restrict__ x) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gr = blockIdx.x * 4 + warp_id;
    if (gr >= 2 * rows) return;
    bool second = (gr >= rows);
    int row = second ? (gr - rows) : gr;
    const float* W = second ? Wb : Wa;
    float* y = second ? yb : ya;
    const float* wrow = W + static_cast<size_t>(row) * cols;
    float acc = 0.0f;
    int i = lane * 4;
    for (; i + 3 < cols; i += 128) {
        float4 wv = *reinterpret_cast<const float4*>(wrow + i);
        float4 xv = *reinterpret_cast<const float4*>(x + i);
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    for (int j = i; j < cols; ++j) acc += wrow[j] * x[j];
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

void f32_gemv2(const float* Wa, float* ya, const float* Wb, float* yb, const float* x, int rows, int cols, cudaStream_t s) {
    int blocks = (2 * rows + 3) / 4;
    k_f32_gemv2<<<blocks, 128, 0, s>>>(Wa, ya, Wb, yb, rows, cols, x);
}

// ---------------------------------------------------------------------------
// Grouped RMSNorm with (1 + weight) — exact AgnesMoeTextRMSNorm!
// ---------------------------------------------------------------------------
__global__ void k_rmsnorm_1plus_grouped(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int group_size, float eps) {
    int g = blockIdx.x;
    const float* xg = x + g * group_size;
    const float* wg = w + g * group_size;
    float* yg = y + g * group_size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = xg[i];
        sum_sq += v * v;
    }
    // Block reduction via shared memory
    __shared__ float sdata[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) sdata[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        float val = (lane < nw) ? sdata[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) sdata[0] = rsqrtf(val / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    float inv = sdata[0];
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        yg[i] = xg[i] * inv * (1.0f + wg[i]);
    }
}

void rmsnorm_1plus_grouped(const float* x, const float* w, float* y, int total_dim, int group_size, float eps, cudaStream_t s) {
    int ng = total_dim / group_size;
    int tpb = (group_size >= 256) ? 256 : 128;
    k_rmsnorm_1plus_grouped<<<ng, tpb, 0, s>>>(x, w, y, group_size, eps);
}

__global__ void k_layernorm(const float* x, const float* w, const float* b, float* y, int dim, float eps) {
    __shared__ float sm[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    float s = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) s += x[i];
    s = warp_reduce_sum(s);
    if (lane == 0) sm[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sm[0] = v / static_cast<float>(dim);
    }
    __syncthreads();
    float mean = sm[0];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = x[i] - mean;
        sq += d * d;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        y[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

void layernorm_f32(const float* x, const float* w, const float* b, float* y, int dim, float eps, cudaStream_t s) {
    k_layernorm<<<1, 256, 0, s>>>(x, w, b, y, dim, eps);
}

// ---------------------------------------------------------------------------
// Hyper-connections & elementwise ops
// ---------------------------------------------------------------------------
__global__ void k_silu_div(float* x, int n, float div) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu_f(x[i] / div);
}
void silu_div_f32(float* x, int n, float div, cudaStream_t s) {
    k_silu_div<<<(n + 255) / 256, 256, 0, s>>>(x, n, div);
}

__global__ void k_hc_mix(const float* h_norm, const float* up_logits, float* out, int hc_count, int hidden) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden) return;
    float sum = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        float w = sigmoid_f(up_logits[c * hidden + d]);
        sum += w * h_norm[c * hidden + d];
    }
    out[d] = sum / static_cast<float>(hc_count);
}
void hc_mix_input(const float* h_norm, const float* up_logits, float* mixed_out, int hc_count, int hidden, cudaStream_t s) {
    k_hc_mix<<<(hidden + 255) / 256, 256, 0, s>>>(h_norm, up_logits, mixed_out, hc_count, hidden);
}

__global__ void k_hc_inject(const float* h_prev, const float* block_out, const float* inject_logits, float* h_out, int hc_count, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hc_count * hidden;
    if (idx >= total) return;
    int c = idx / hidden;
    int d = idx % hidden;
    float inj_w = 2.0f * sigmoid_f(inject_logits[c] / static_cast<float>(hc_count));
    h_out[idx] = h_prev[idx] + block_out[d] * inj_w;
}
void hc_inject_residual(const float* h_prev, const float* block_out, const float* inject_logits, float* h_out, int hc_count, int hidden, cudaStream_t s) {
    int total = hc_count * hidden;
    k_hc_inject<<<(total + 255) / 256, 256, 0, s>>>(h_prev, block_out, inject_logits, h_out, hc_count, hidden);
}

__global__ void k_silu_mul(const float* g, const float* u, float* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = silu_f(g[i]) * u[i];
}
void silu_mul_f32(const float* gate, const float* up, float* out, int n, cudaStream_t s) {
    k_silu_mul<<<(n + 255) / 256, 256, 0, s>>>(gate, up, out, n);
}

__global__ void k_gelu_tanh(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    const float kSqrt2OverPi = 0.7978845608f;
    float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    x[i] = 0.5f * v * (1.0f + tanhf(inner));
}
void gelu_tanh_f32(float* x, int n, cudaStream_t s) {
    k_gelu_tanh<<<(n + 255) / 256, 256, 0, s>>>(x, n);
}

__global__ void k_add_inplace(float* dst, const float* src, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i] * scale;
}
void add_inplace_f32(float* dst, const float* src, int n, float scale, cudaStream_t s) {
    k_add_inplace<<<(n + 255) / 256, 256, 0, s>>>(dst, src, n, scale);
}

__global__ void k_repeat_streams(const float* src, float* dst, int total, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = src[i % hidden];
}
void repeat_streams_f32(const float* src, float* dst, int hc_count, int hidden, cudaStream_t s) {
    int tot = hc_count * hidden;
    k_repeat_streams<<<(tot + 255) / 256, 256, 0, s>>>(src, dst, tot, hidden);
}

__global__ void k_sig_mul(float* out, const float* gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= sigmoid_f(gate[i]);
}
void sigmoid_mul_gate_f32(float* out, const float* gate, int n, cudaStream_t s) {
    k_sig_mul<<<(n + 255) / 256, 256, 0, s>>>(out, gate, n);
}

__global__ void k_sig_scalar_mul(const float* logit1, float* vec, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) vec[i] *= sigmoid_f(logit1[0]);
}
void sigmoid_scalar_mul_f32(const float* logit1, float* vec, int n, cudaStream_t s) {
    k_sig_scalar_mul<<<(n + 255) / 256, 256, 0, s>>>(logit1, vec, n);
}

// ---------------------------------------------------------------------------
// PLE gating & dilated depthwise conv
// ---------------------------------------------------------------------------
__global__ void k_ple_gate(const float* key_n, const float* query_n, const float* val, float* out, int hidden) {
    int c = blockIdx.x; // 0..3
    const float* kc = key_n + c * hidden;
    const float* qc = query_n + c * hidden;
    float* oc = out + c * hidden;
    __shared__ float sm[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) dot += kc[i] * qc[i];
    dot = warp_reduce_sum(dot);
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            float g = v * rsqrtf(static_cast<float>(hidden));
            float sg = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g >= 0.0f ? 1.0f : -1.0f);
            sm[0] = sigmoid_f(sg);
        }
    }
    __syncthreads();
    float gate = sm[0];
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        oc[i] = gate * val[i];
    }
}
void ple_gate_f32(const float* key_norm, const float* query_norm, const float* value, float* gated_out, int hc_count, int hidden, cudaStream_t s) {
    k_ple_gate<<<hc_count, 256, 0, s>>>(key_norm, query_norm, value, gated_out, hidden);
}

__global__ void k_ple_conv_step(
    float* conv_state, const float* x_norm, const float* w, float* out_add,
    int channels, int state_len, int kernel, int dilation) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    float* st = conv_state + ch * state_len;
    const float* wc = w + ch * kernel;
    float xn = x_norm[ch];
    // Window ends at xn; dilated taps at offsets: -3*dilation, -2*dilation, -1*dilation, 0
    float acc = xn * wc[kernel - 1];
    for (int k = 0; k < kernel - 1; ++k) {
        int dist = (kernel - 1 - k) * dilation;
        acc += st[state_len - dist] * wc[k];
    }
    out_add[ch] += silu_f(acc);
    // Shift state left by 1 and append xn
    for (int j = 0; j < state_len - 1; ++j) st[j] = st[j + 1];
    st[state_len - 1] = xn;
}
void ple_dilated_conv_step(float* conv_state, const float* gated_norm, const float* weight, float* out_add, int channels, int state_len, int kernel, int dilation, cudaStream_t s) {
    k_ple_conv_step<<<(channels + 255) / 256, 256, 0, s>>>(conv_state, gated_norm, weight, out_add, channels, state_len, kernel, dilation);
}

// ---------------------------------------------------------------------------
// Gated DeltaNet conv + recurrence (matches torch_recurrent_gated_delta_rule)
// ---------------------------------------------------------------------------
__global__ void k_deltanet_conv_silu(float* conv_state, const float* x_new, const float* weight, float* out, int channels, int kernel) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    int sl = kernel - 1; // 3
    float* st = conv_state + ch * sl;
    const float* wc = weight + ch * kernel;
    float x = x_new[ch];
    float acc = x * wc[sl];
    for (int k = 0; k < sl; ++k) acc += st[k] * wc[k];
    out[ch] = silu_f(acc);
    for (int k = 0; k < sl - 1; ++k) st[k] = st[k + 1];
    if (sl > 0) st[sl - 1] = x;
}
void deltanet_conv_silu_step(float* conv_state, const float* x_new, const float* weight, float* out, int channels, int kernel, cudaStream_t s) {
    k_deltanet_conv_silu<<<(channels + 255) / 256, 256, 0, s>>>(conv_state, x_new, weight, out, channels, kernel);
}

// 32 blocks (1 per value head), 256 threads: two thread groups split the k dimension
// (k = 0..63 and 64..127) to halve the recurrence loop latency per block.
// S_vh shape: [128, 128] row-major [k, v], coalesced along v!
__global__ void k_deltanet_recurrence(
    const float* __restrict__ mixed_qkv, // [2048 q | 2048 k | 4096 v]
    const float* __restrict__ z,         // [32, 128]
    const float* __restrict__ a_raw,     // [32]
    const float* __restrict__ b_raw,     // [32]
    const float* __restrict__ A_log,     // [32]
    const float* __restrict__ dt_bias,   // [32]
    const float* __restrict__ norm_w,    // [128]
    float* __restrict__ state,           // [32, 128, 128]
    float* __restrict__ out,             // [32, 128]
    int num_k_heads, int num_v_heads, int head_dim, float eps) {
    int vh = blockIdx.x;
    int t = threadIdx.x;            // 0..255
    int v_idx = t & 127;            // 0..127
    int half = t >> 7;              // 0 or 1
    int ratio = num_v_heads / num_k_heads;
    int kh = vh / ratio;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sm_red[4];
    __shared__ float sm_kv[128];
    __shared__ float sm_delta[128];
    __shared__ float sm_o[128];

    const float* q_ptr = mixed_qkv + kh * head_dim;
    const float* k_ptr = mixed_qkv + num_k_heads * head_dim + kh * head_dim;
    const float* v_ptr = mixed_qkv + 2 * num_k_heads * head_dim + vh * head_dim;

    int lane = t & 31;
    int wid = t >> 5;
    float qv = 0.0f, kv = 0.0f;
    if (t < 128) { qv = q_ptr[t]; kv = k_ptr[t]; }
    float vv = v_ptr[v_idx];

    // L2 normalize q and k (eps = 1e-6)
    float qsq = warp_reduce_sum(qv * qv);
    float ksq = warp_reduce_sum(kv * kv);
    if (t < 128 && lane == 0) sm_red[wid] = qsq;
    __syncthreads();
    if (t < 32) {
        float x = (lane < 4) ? sm_red[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) sm_red[0] = rsqrtf(x + 1e-6f) * rsqrtf(static_cast<float>(head_dim));
    }
    __syncthreads();
    float q_scale = sm_red[0];

    if (t < 128 && lane == 0) sm_red[wid] = ksq;
    __syncthreads();
    if (t < 32) {
        float x = (lane < 4) ? sm_red[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) sm_red[0] = rsqrtf(x + 1e-6f);
    }
    __syncthreads();
    float k_scale = sm_red[0];

    if (t < 128) {
        sq[t] = qv * q_scale;
        sk[t] = kv * k_scale;
    }
    __syncthreads();

    float beta = sigmoid_f(b_raw[vh]);
    float adt = a_raw[vh] + dt_bias[vh];
    float softplus_adt = (adt > 20.0f) ? adt : log1pf(__expf(adt));
    float g = -__expf(A_log[vh]) * softplus_adt;
    float decay = __expf(g);

    float* S = state + static_cast<size_t>(vh) * head_dim * head_dim;
    int half_k = head_dim >> 1;
    int k_start = half * half_k;
    int k_end = k_start + half_k;

    // 1. Decay & read partial kv_mem[v_idx] over this half of k
    float kv_mem = 0.0f;
    for (int k = k_start; k < k_end; ++k) {
        float s_val = S[k * head_dim + v_idx] * decay;
        S[k * head_dim + v_idx] = s_val;
        kv_mem += s_val * sk[k];
    }
    if (half == 1) sm_kv[v_idx] = kv_mem;
    __syncthreads();
    if (half == 0) sm_delta[v_idx] = (vv - (kv_mem + sm_kv[v_idx])) * beta;
    __syncthreads();
    float delta = sm_delta[v_idx];

    // 2. Delta update & partial output over this half of k
    float o_val = 0.0f;
    for (int k = k_start; k < k_end; ++k) {
        float s_val = S[k * head_dim + v_idx] + sk[k] * delta;
        S[k * head_dim + v_idx] = s_val;
        o_val += s_val * sq[k];
    }
    if (half == 1) sm_o[v_idx] = o_val;
    __syncthreads();
    if (half == 0) sm_o[v_idx] += o_val;
    __syncthreads();

    // 3. Fused Gated RMSNorm on the 128 v elements
    if (t < 128) {
        float ov = sm_o[t];
        float osq = warp_reduce_sum(ov * ov);
        if (lane == 0) sm_red[wid] = osq;
    }
    __syncthreads();
    if (t < 32) {
        float x = (lane < 4) ? sm_red[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) sm_red[0] = rsqrtf(x / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    if (half == 0) {
        int vi = t;
        float o_norm = sm_o[vi] * sm_red[0] * norm_w[vi];
        out[vh * head_dim + vi] = o_norm * sigmoid_f(z[vh * head_dim + vi]);
    }
}

void deltanet_recurrence_step(
    const float* mixed_qkv, const float* z, const float* a_raw, const float* b_raw,
    const float* A_log, const float* dt_bias, const float* norm_w,
    float* state, float* out,
    int num_k_heads, int num_v_heads, int head_dim, float eps, cudaStream_t s) {
    k_deltanet_recurrence<<<num_v_heads, 2 * head_dim, 0, s>>>(
        mixed_qkv, z, a_raw, b_raw, A_log, dt_bias, norm_w, state, out,
        num_k_heads, num_v_heads, head_dim, eps);
}

// ---------------------------------------------------------------------------
// Partial M-RoPE (rotary_dim=64, interleaved sections [11, 11, 10])
// ---------------------------------------------------------------------------
__device__ __forceinline__ int mrope_pos_for_pair(int pair_idx, int pos_t, int pos_h, int pos_w) {
    // mrope_section = [11, 11, 10]: offset 1 len 33 -> H, offset 2 len 30 -> W, else T
    if (pair_idx < 33 && (pair_idx % 3) == 1) return pos_h;
    if (pair_idx < 30 && (pair_idx % 3) == 2) return pos_w;
    return pos_t;
}

__global__ void k_apply_partial_mrope(
    float* vec, int num_heads, int head_dim, int rotary_dim,
    int pos_t, int pos_h, int pos_w, float theta, const int* __restrict__ d_args) {
    int h = blockIdx.x;
    int i = threadIdx.x; // 0 .. rotary_dim/2 - 1
    int half_r = rotary_dim >> 1;
    if (h >= num_heads || i >= half_r) return;
    if (d_args) { pos_t = d_args[0]; pos_h = d_args[1]; pos_w = d_args[2]; }
    int pos = mrope_pos_for_pair(i, pos_t, pos_h, pos_w);
    float freq = powf(theta, -static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
    float angle = static_cast<float>(pos) * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float* vh = vec + h * head_dim;
    float x0 = vh[i];
    float x1 = vh[i + half_r];
    vh[i]          = x0 * c - x1 * s;
    vh[i + half_r] = x1 * c + x0 * s;
}

void apply_partial_mrope(float* vec, int num_heads, int head_dim, int rotary_dim,
                         int pos_t, int pos_h, int pos_w, float theta, cudaStream_t s) {
    k_apply_partial_mrope<<<num_heads, rotary_dim / 2, 0, s>>>(
        vec, num_heads, head_dim, rotary_dim, pos_t, pos_h, pos_w, theta, nullptr);
}

void apply_partial_mrope_dev(float* vec, int num_heads, int head_dim, int rotary_dim,
                             const int* d_args, float theta, cudaStream_t s) {
    k_apply_partial_mrope<<<num_heads, rotary_dim / 2, 0, s>>>(
        vec, num_heads, head_dim, rotary_dim, 0, 0, 0, theta, d_args);
}

// One block (head_dim=256 threads) per head: RMSNorm(1+w) + partial M-RoPE + copy gate.
// Grid = num_heads so all heads run in a single kernel launch.
__global__ void k_q_head_norm_rope_gate(
    const float* __restrict__ q_all, const float* __restrict__ w,
    float* __restrict__ q_out_all, float* __restrict__ gate_out_all,
    int num_heads, int head_dim, int rotary_dim,
    int pos_t, int pos_h, int pos_w, float theta, float eps, const int* __restrict__ d_args) {
    int h = blockIdx.x;
    if (h >= num_heads) return;
    int t = threadIdx.x;
    if (d_args) { pos_t = d_args[0]; pos_h = d_args[1]; pos_w = d_args[2]; }
    const float* qp = q_all + h * 2 * head_dim;
    float* q_out = q_out_all + h * head_dim;
    float* gate_out = gate_out_all + h * head_dim;
    __shared__ float s[256];
    __shared__ float sm[8];
    int lane = t & 31;
    int wid = t >> 5;
    int nw = blockDim.x >> 5;
    float v = qp[t];
    float sq = warp_reduce_sum(v * v);
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < nw) ? sm[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) sm[0] = rsqrtf(x / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    s[t] = qp[t] * sm[0] * (1.0f + w[t]);
    gate_out[t] = qp[head_dim + t];
    __syncthreads();
    int half_r = rotary_dim >> 1;
    if (t < half_r) {
        int pos = mrope_pos_for_pair(t, pos_t, pos_h, pos_w);
        float freq = powf(theta, -static_cast<float>(2 * t) / static_cast<float>(rotary_dim));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float sn = sinf(angle);
        float x0 = s[t];
        float x1 = s[t + half_r];
        q_out[t] = x0 * c - x1 * sn;
        q_out[t + half_r] = x1 * c + x0 * sn;
    } else if (t >= rotary_dim) {
        q_out[t] = s[t];
    }
}

void q_head_norm_rope_gate(
    const float* q_all, const float* norm_w, float* q_out_all, float* gate_out_all,
    int num_heads, int head_dim, int rotary_dim,
    int pos_t, int pos_h, int pos_w, float theta, float eps, cudaStream_t s) {
    k_q_head_norm_rope_gate<<<num_heads, head_dim, 0, s>>>(
        q_all, norm_w, q_out_all, gate_out_all, num_heads, head_dim, rotary_dim,
        pos_t, pos_h, pos_w, theta, eps, nullptr);
}

void q_head_norm_rope_gate_dev(
    const float* q_all, const float* norm_w, float* q_out_all, float* gate_out_all,
    int num_heads, int head_dim, int rotary_dim,
    const int* d_args, float theta, float eps, cudaStream_t s) {
    k_q_head_norm_rope_gate<<<num_heads, head_dim, 0, s>>>(
        q_all, norm_w, q_out_all, gate_out_all, num_heads, head_dim, rotary_dim,
        0, 0, 0, theta, eps, d_args);
}

// ---------------------------------------------------------------------------
// KV Cache FP16 store
// ---------------------------------------------------------------------------
__global__ void k_kv_store_fp16(
    const float* k_f32, const float* v_f32, __half* k_cache, __half* v_cache,
    int pos, int kv_dim, const int* __restrict__ d_args) {
    if (d_args) pos = d_args[3];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    size_t off = static_cast<size_t>(pos) * kv_dim + i;
    k_cache[off] = __float2half(k_f32[i]);
    v_cache[off] = __float2half(v_f32[i]);
}

void kv_store_fp16(const float* k_f32, const float* v_f32, __half* k_cache, __half* v_cache,
                   int pos, int num_kv_heads, int head_dim, int max_ctx, cudaStream_t s) {
    (void)max_ctx;
    int kv_dim = num_kv_heads * head_dim;
    k_kv_store_fp16<<<(kv_dim + 255) / 256, 256, 0, s>>>(k_f32, v_f32, k_cache, v_cache, pos, kv_dim, nullptr);
}

void kv_store_fp16_dev(const float* k_f32, const float* v_f32, __half* k_cache, __half* v_cache,
                       const int* d_args, int num_kv_heads, int head_dim, int max_ctx, cudaStream_t s) {
    (void)max_ctx;
    int kv_dim = num_kv_heads * head_dim;
    k_kv_store_fp16<<<(kv_dim + 255) / 256, 256, 0, s>>>(k_f32, v_f32, k_cache, v_cache, 0, kv_dim, d_args);
}

// ---------------------------------------------------------------------------
// QSA Indexer update + compressed group scoring + top-k selection
// ---------------------------------------------------------------------------
__global__ void k_qsa_indexer_update(
    const float* k_raw, const float* k_norm_w,
    float* tail_k, int* tail_pos, float* comp_k_cache,
    int seq_pos, int pos_t, int pos_h, int pos_w,
    int compress_ratio, int head_dim, int rotary_dim, float theta, float eps,
    const int* __restrict__ d_args) {
    if (d_args) { seq_pos = d_args[3]; pos_t = d_args[0]; pos_h = d_args[1]; pos_w = d_args[2]; }
    int slot = seq_pos % compress_ratio;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        tail_k[slot * head_dim + i] = k_raw[i];
    }
    if (threadIdx.x == 0) {
        tail_pos[slot * 3 + 0] = pos_t;
        tail_pos[slot * 3 + 1] = pos_h;
        tail_pos[slot * 3 + 2] = pos_w;
    }
    __syncthreads();
    if (slot == compress_ratio - 1) {
        // Complete group! Mean pool -> k_layernorm -> partial M-RoPE using group-start pos
        int gidx = seq_pos / compress_ratio;
        __shared__ float pooled[128];
        __shared__ float sm[4];
        float v = 0.0f;
        for (int s = 0; s < compress_ratio; ++s) v += tail_k[s * head_dim + threadIdx.x];
        v /= static_cast<float>(compress_ratio);
        float sq = warp_reduce_sum(v * v);
        int lane = threadIdx.x & 31;
        int wid = threadIdx.x >> 5;
        if (lane == 0) sm[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 4) ? sm[lane] : 0.0f;
            t = warp_reduce_sum(t);
            if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        pooled[threadIdx.x] = v * sm[0] * (1.0f + k_norm_w[threadIdx.x]);
        __syncthreads();
        int half_r = rotary_dim >> 1;
        if (threadIdx.x < half_r) {
            int i = threadIdx.x;
            int p = mrope_pos_for_pair(i, tail_pos[0], tail_pos[1], tail_pos[2]);
            float freq = powf(theta, -static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
            float angle = static_cast<float>(p) * freq;
            float c = cosf(angle), s = sinf(angle);
            float x0 = pooled[i], x1 = pooled[i + half_r];
            pooled[i] = x0 * c - x1 * s;
            pooled[i + half_r] = x1 * c + x0 * s;
        }
        __syncthreads();
        comp_k_cache[gidx * head_dim + threadIdx.x] = pooled[threadIdx.x];
    }
}

__global__ void k_qsa_score_and_select(
    const float* q_ind, const float* comp_k_cache, float* group_scores,
    int num_complete_groups, int n_heads, int head_dim,
    int* out_topk_groups, int group_budget, int* out_num_selected,
    const int* __restrict__ d_args, int compress_ratio) {
    if (d_args && compress_ratio > 0) num_complete_groups = (d_args[3] + 1) / compress_ratio;
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < num_complete_groups) {
        const float* kg = comp_k_cache + g * head_dim;
        float total = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float* qh = q_ind + h * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += qh[d] * kg[d];
            if (dot > 0.0f) total += dot; // ReLU!
        }
        group_scores[g] = total * rsqrtf(static_cast<float>(head_dim));
    }
    // Single-thread selection when small, or keep top group_budget
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // When num_complete_groups <= group_budget (i.e. seq_len <= 2048), select all
        if (num_complete_groups <= group_budget) {
            for (int i = 0; i < num_complete_groups; ++i) out_topk_groups[i] = i;
            *out_num_selected = num_complete_groups;
        }
    }
}

// Fast top-k selection for long contexts (num_complete_groups > group_budget)
// Parallel bitonic sort in shared memory for up to 2048 groups (max_ctx 8192).
__global__ void k_qsa_topk_long(
    float* group_scores, int num_complete_groups, int* out_topk_groups, int group_budget, int* out_num_selected,
    const int* __restrict__ d_args, int compress_ratio) {
    if (d_args && compress_ratio > 0) num_complete_groups = (d_args[3] + 1) / compress_ratio;
    if (num_complete_groups <= group_budget) {
        if (threadIdx.x == 0) {
            for (int i = 0; i < num_complete_groups; ++i) out_topk_groups[i] = i;
            *out_num_selected = num_complete_groups;
        }
        return;
    }
    constexpr int kN = 2048;
    __shared__ float s_val[kN];
    __shared__ int s_idx[kN];
    if (num_complete_groups > kN) {
        // Fallback for contexts beyond 8192: serial selection
        if (threadIdx.x == 0) {
            for (int k = 0; k < group_budget; ++k) {
                float best_s = -1e30f;
                int best_i = 0;
                for (int g = 0; g < num_complete_groups; ++g) {
                    if (group_scores[g] > best_s) { best_s = group_scores[g]; best_i = g; }
                }
                out_topk_groups[k] = best_i;
                group_scores[best_i] = -1e30f;
            }
            *out_num_selected = group_budget;
        }
        return;
    }
    int n_pow2 = 1;
    while (n_pow2 < num_complete_groups) n_pow2 <<= 1;
    for (int i = threadIdx.x; i < n_pow2; i += blockDim.x) {
        if (i < num_complete_groups) { s_val[i] = group_scores[i]; s_idx[i] = i; }
        else { s_val[i] = -1e30f; s_idx[i] = -1; }
    }
    __syncthreads();
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < n_pow2; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool desc = ((i & k) == 0);
                    bool swap_it = desc ? (s_val[i] < s_val[ixj]) : (s_val[i] > s_val[ixj]);
                    if (swap_it) {
                        float tv = s_val[i]; s_val[i] = s_val[ixj]; s_val[ixj] = tv;
                        int ti = s_idx[i]; s_idx[i] = s_idx[ixj]; s_idx[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    int k_out = (group_budget < num_complete_groups) ? group_budget : num_complete_groups;
    for (int i = threadIdx.x; i < k_out; i += blockDim.x) out_topk_groups[i] = s_idx[i];
    if (threadIdx.x == 0) *out_num_selected = k_out;
}

void qsa_indexer_push_and_score(
    const float* q_ind, const float* k_raw, const float* k_norm_w,
    float* tail_k, int* tail_pos, float* comp_k_cache, float* group_scores,
    int seq_pos, int pos_t, int pos_h, int pos_w, int compress_ratio,
    int n_heads, int head_dim, int rotary_dim, float theta, float eps,
    int* out_topk_groups, int group_budget, int* out_num_selected, cudaStream_t s) {
    k_qsa_indexer_update<<<1, head_dim, 0, s>>>(
        k_raw, k_norm_w, tail_k, tail_pos, comp_k_cache,
        seq_pos, pos_t, pos_h, pos_w, compress_ratio, head_dim, rotary_dim, theta, eps, nullptr);
    int num_complete = (seq_pos + 1) / compress_ratio;
    if (num_complete > 0) {
        int blocks = (num_complete + 127) / 128;
        k_qsa_score_and_select<<<blocks, 128, 0, s>>>(
            q_ind, comp_k_cache, group_scores, num_complete, n_heads, head_dim,
            out_topk_groups, group_budget, out_num_selected, nullptr, 0);
        if (num_complete > group_budget) {
            k_qsa_topk_long<<<1, 256, 0, s>>>(group_scores, num_complete, out_topk_groups, group_budget, out_num_selected, nullptr, 0);
        }
    } else {
        k_qsa_topk_long<<<1, 256, 0, s>>>(group_scores, 0, out_topk_groups, group_budget, out_num_selected, nullptr, 0);
    }
}

void qsa_indexer_push_and_score_dev(
    const float* q_ind, const float* k_raw, const float* k_norm_w,
    float* tail_k, int* tail_pos, float* comp_k_cache, float* group_scores,
    const int* d_args, int compress_ratio,
    int n_heads, int head_dim, int rotary_dim, float theta, float eps,
    int* out_topk_groups, int group_budget, int* out_num_selected, int max_groups, cudaStream_t s) {
    k_qsa_indexer_update<<<1, head_dim, 0, s>>>(
        k_raw, k_norm_w, tail_k, tail_pos, comp_k_cache,
        0, 0, 0, 0, compress_ratio, head_dim, rotary_dim, theta, eps, d_args);
    int blocks = (max_groups + 127) / 128;
    if (blocks < 1) blocks = 1;
    k_qsa_score_and_select<<<blocks, 128, 0, s>>>(
        q_ind, comp_k_cache, group_scores, 0, n_heads, head_dim,
        out_topk_groups, group_budget, out_num_selected, d_args, compress_ratio);
    k_qsa_topk_long<<<1, 256, 0, s>>>(
        group_scores, 0, out_topk_groups, group_budget, out_num_selected, d_args, compress_ratio);
}

// ---------------------------------------------------------------------------
// Sparse GQA Decode Attention — split-K over selected groups.
// Grid: num_q_heads * splits blocks, each does a strided subset of groups and
// writes partial (m, l, o) to scratch. A combine kernel merges the splits.
// ---------------------------------------------------------------------------
__global__ void k_sparse_gqa_split(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ selected_groups,
    const int* __restrict__ num_selected_ptr,
    int seq_len, int compress_ratio,
    int num_q_heads, int num_kv_heads, int head_dim,
    float* __restrict__ scratch, int splits, const int* __restrict__ d_args) {
    if (d_args) seq_len = d_args[3] + 1;
    int qh = blockIdx.x / splits;
    int split = blockIdx.x % splits;
    int d = threadIdx.x; // 0..255
    int kvh = qh / (num_q_heads / num_kv_heads);
    int kv_dim = num_kv_heads * head_dim;
    float scale = rsqrtf(static_cast<float>(head_dim));
    __shared__ float sm[8];
    float qv = q[qh * head_dim + d] * scale;
    int lane = d & 31;
    int wid = d >> 5;
    int nw = blockDim.x >> 5;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_i = 0.0f;
    auto attend_token = [&](int tok_idx) {
        const __half* kt = k_cache + static_cast<size_t>(tok_idx) * kv_dim + kvh * head_dim;
        const __half* vt = v_cache + static_cast<size_t>(tok_idx) * kv_dim + kvh * head_dim;
        float dot = warp_reduce_sum(qv * __half2float(kt[d]));
        if (lane == 0) sm[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < nw) ? sm[lane] : 0.0f;
            t = warp_reduce_sum(t);
            if (lane == 0) sm[0] = t;
        }
        __syncthreads();
        float s_val = sm[0];
        float m_new = fmaxf(m_i, s_val);
        float alpha = __expf(m_i - m_new);
        float p = __expf(s_val - m_new);
        l_i = l_i * alpha + p;
        o_i = o_i * alpha + p * __half2float(vt[d]);
        m_i = m_new;
        __syncthreads();
    };

    int n_groups = num_selected_ptr ? (*num_selected_ptr) : 0;
    for (int gi = split; gi < n_groups; gi += splits) {
        int g = selected_groups[gi];
        int base = g * compress_ratio;
        for (int o = 0; o < compress_ratio; ++o) {
            int tok = base + o;
            if (tok < seq_len) attend_token(tok);
        }
    }
    if (split == 0) {
        int tail_start = (seq_len / compress_ratio) * compress_ratio;
        for (int tok = tail_start; tok < seq_len; ++tok) attend_token(tok);
    }

    float* dst = scratch + (static_cast<size_t>(qh) * splits + split) * (2 + head_dim);
    if (d == 0) { dst[0] = m_i; dst[1] = l_i; }
    dst[2 + d] = o_i;
}

__global__ void k_sparse_gqa_combine(
    const float* __restrict__ gate,
    const float* __restrict__ scratch,
    int head_dim, int splits, float* __restrict__ out) {
    int qh = blockIdx.x;
    int d = threadIdx.x;
    float m = -1e30f;
    for (int s = 0; s < splits; ++s) {
        const float* sp = scratch + (static_cast<size_t>(qh) * splits + s) * (2 + head_dim);
        m = fmaxf(m, sp[0]);
    }
    float l = 0.0f, o = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* sp = scratch + (static_cast<size_t>(qh) * splits + s) * (2 + head_dim);
        float w = __expf(sp[0] - m);
        l += sp[1] * w;
        o += sp[2 + d] * w;
    }
    float res = (l > 0.0f) ? (o / l) : 0.0f;
    out[qh * head_dim + d] = res * sigmoid_f(gate[qh * head_dim + d]);
}

void sparse_gqa_decode_attn(
    const float* q, const float* gate, const __half* k_cache, const __half* v_cache,
    const int* selected_groups, const int* num_selected_ptr,
    int seq_len, int compress_ratio, int num_q_heads, int num_kv_heads, int head_dim, int max_ctx,
    float* out, float* scratch, int splits, cudaStream_t s) {
    (void)max_ctx;
    k_sparse_gqa_split<<<num_q_heads * splits, head_dim, 0, s>>>(
        q, gate, k_cache, v_cache, selected_groups, num_selected_ptr,
        seq_len, compress_ratio, num_q_heads, num_kv_heads, head_dim, scratch, splits, nullptr);
    k_sparse_gqa_combine<<<num_q_heads, head_dim, 0, s>>>(
        gate, scratch, head_dim, splits, out);
}

void sparse_gqa_decode_attn_dev(
    const float* q, const float* gate, const __half* k_cache, const __half* v_cache,
    const int* selected_groups, const int* num_selected_ptr,
    const int* d_args, int compress_ratio, int num_q_heads, int num_kv_heads, int head_dim, int max_ctx,
    float* out, float* scratch, int splits, cudaStream_t s) {
    (void)max_ctx;
    k_sparse_gqa_split<<<num_q_heads * splits, head_dim, 0, s>>>(
        q, gate, k_cache, v_cache, selected_groups, num_selected_ptr,
        0, compress_ratio, num_q_heads, num_kv_heads, head_dim, scratch, splits, d_args);
    k_sparse_gqa_combine<<<num_q_heads, head_dim, 0, s>>>(
        gate, scratch, head_dim, splits, out);
}

__global__ void k_dense_gqa_decode(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    int seq_len, int num_q_heads, int num_kv_heads, int head_dim, float* out) {
    int qh = blockIdx.x;
    int d = threadIdx.x;
    int kvh = qh / (num_q_heads / num_kv_heads);
    int kv_dim = num_kv_heads * head_dim;
    float scale = rsqrtf(static_cast<float>(head_dim));
    __shared__ float sq[256];
    __shared__ float sm[8];
    sq[d] = q[qh * head_dim + d] * scale;
    __syncthreads();
    int lane = d & 31, wid = d >> 5, nw = blockDim.x >> 5;
    float m_i = -1e30f, l_i = 0.0f, o_i = 0.0f;
    for (int tok = 0; tok < seq_len; ++tok) {
        const __half* kt = k_cache + static_cast<size_t>(tok) * kv_dim + kvh * head_dim;
        const __half* vt = v_cache + static_cast<size_t>(tok) * kv_dim + kvh * head_dim;
        float dot = warp_reduce_sum(sq[d] * __half2float(kt[d]));
        if (lane == 0) sm[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < nw) ? sm[lane] : 0.0f;
            t = warp_reduce_sum(t);
            if (lane == 0) sm[0] = t;
        }
        __syncthreads();
        float s_val = sm[0];
        float m_new = fmaxf(m_i, s_val);
        float alpha = __expf(m_i - m_new);
        float p = __expf(s_val - m_new);
        l_i = l_i * alpha + p;
        o_i = o_i * alpha + p * __half2float(vt[d]);
        m_i = m_new;
    }
    float res = (l_i > 0.0f) ? (o_i / l_i) : 0.0f;
    out[qh * head_dim + d] = res * sigmoid_f(gate[qh * head_dim + d]);
}

void dense_gqa_decode_attn(
    const float* q, const float* gate, const __half* k_cache, const __half* v_cache,
    int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int max_ctx,
    float* out, cudaStream_t s) {
    (void)max_ctx;
    k_dense_gqa_decode<<<num_q_heads, head_dim, 0, s>>>(
        q, gate, k_cache, v_cache, seq_len, num_q_heads, num_kv_heads, head_dim, out);
}

// ---------------------------------------------------------------------------
// Router softmax + top-k normalize
// ---------------------------------------------------------------------------
__global__ void k_router_topk(const float* logits, int num_experts, int top_k, int* out_idx, float* out_w) {
    // One block of 256 threads: one expert per thread (num_experts == 256).
    __shared__ float sp[256];
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    int t = threadIdx.x;
    int lane = t & 31;
    int wid = t >> 5;
    float v = (t < num_experts) ? logits[t] : -1e30f;

    // Max
    float m = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
    if (lane == 0) sm_val[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? sm_val[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) x = fmaxf(x, __shfl_down_sync(0xFFFFFFFFu, x, off));
        if (lane == 0) sm_val[0] = x;
    }
    __syncthreads();
    float mx = sm_val[0];
    float p = (t < num_experts) ? __expf(v - mx) : 0.0f;

    // Sum
    float s = p;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    if (lane == 0) sm_val[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? sm_val[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) x += __shfl_down_sync(0xFFFFFFFFu, x, off);
        if (lane == 0) sm_val[0] = 1.0f / (x > 0.0f ? x : 1.0f);
    }
    __syncthreads();
    sp[t] = p * sm_val[0];
    __syncthreads();

    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = (t < num_experts) ? sp[t] : -1.0f;
        int bi = t;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_val[wid] = bv; sm_idx[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float xv = (lane < 8) ? sm_val[lane] : -1.0f;
            int xi = (lane < 8) ? sm_idx[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, xv, off);
                int oi = __shfl_down_sync(0xFFFFFFFFu, xi, off);
                if (ov > xv) { xv = ov; xi = oi; }
            }
            if (lane == 0) { sm_val[0] = xv; sm_idx[0] = xi; out_idx[k] = xi; out_w[k] = xv; }
        }
        __syncthreads();
        wsum += sm_val[0];
        int b = sm_idx[0];
        if (t == b) sp[t] = -1.0f;
        __syncthreads();
    }
    if (t < top_k) out_w[t] *= 1.0f / (wsum > 0.0f ? wsum : 1.0f);
}

void router_softmax_topk(const float* logits, int num_experts, int top_k,
                         int* out_indices, float* out_weights, cudaStream_t s) {
    k_router_topk<<<1, 256, 0, s>>>(logits, num_experts, top_k, out_indices, out_weights);
}

// ---------------------------------------------------------------------------
// Fast GPU argmax
// ---------------------------------------------------------------------------
__global__ void k_argmax(const float* logits, int n, int* out_idx) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    float best = -1e30f;
    int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best) { best = v; bi = i; }
    }
    s_val[threadIdx.x] = best;
    s_idx[threadIdx.x] = bi;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && s_val[threadIdx.x + stride] > s_val[threadIdx.x]) {
            s_val[threadIdx.x] = s_val[threadIdx.x + stride];
            s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_idx = s_idx[0];
}

void argmax_f32(const float* logits, int n, int* out_idx, cudaStream_t s) {
    k_argmax<<<1, 256, 0, s>>>(logits, n, out_idx);
}

// llama.cpp-style penalties: repeat penalty on sign-correct logits, frequency and
// presence penalties from token counts, plus DRY suffix-repeat penalties.
__global__ void k_apply_sampling_penalties(
    float* __restrict__ logits, int n_vocab,
    const int* __restrict__ ids, const int* __restrict__ counts,
    const float* __restrict__ dry_pen, int n_entries,
    float repeat_penalty, float freq_penalty, float presence_penalty) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_entries) return;
    int id = ids[i];
    if (id < 0 || id >= n_vocab) return;
    float l = logits[id];
    int c = counts[i];
    if (c > 0) {
        if (repeat_penalty != 1.0f) {
            if (l <= 0.0f) l *= repeat_penalty;
            else l /= repeat_penalty;
        }
        l -= static_cast<float>(c) * freq_penalty + presence_penalty;
    }
    l -= dry_pen[i];
    logits[id] = l;
}

void apply_sampling_penalties(
    float* logits, int n_vocab,
    const int* ids, const int* counts, const float* dry_pen,
    int n_entries, float repeat_penalty, float freq_penalty, float presence_penalty,
    cudaStream_t s) {
    if (n_entries <= 0) return;
    int blocks = (n_entries + 127) / 128;
    k_apply_sampling_penalties<<<blocks, 128, 0, s>>>(
        logits, n_vocab, ids, counts, dry_pen, n_entries,
        repeat_penalty, freq_penalty, presence_penalty);
}

// Single-pass GPU top-k/top-p sampling:
// Each thread keeps its own sorted top-KMAX list while scanning the logits once,
// then the block merges the 256 lists by KMAX parallel max rounds.
constexpr int kCandBlocks = 64;
constexpr int kCandK = 32;

// First pass: many blocks scan slices of the logits and keep their top-k candidates.
// This avoids a single SM scanning 248k logits (was ~1.8 ms per token).
__global__ void k_topk_partial(const float* __restrict__ logits, int n, int k,
                               float* __restrict__ out_v, int* __restrict__ out_i) {
    constexpr int KMAX = kCandK;
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ float top_v[KMAX];
    __shared__ int top_i[KMAX];
    const int tid = threadIdx.x;
    float lv[KMAX];
    int li[KMAX];
    int cnt = 0;
    float thr = -1e38f;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = logits[i];
        if (cnt == k && v <= thr) continue;
        int pos = (cnt < k) ? cnt : (k - 1);
        if (cnt < k) cnt++;
        while (pos > 0 && lv[pos - 1] < v) {
            lv[pos] = lv[pos - 1];
            li[pos] = li[pos - 1];
            pos--;
        }
        lv[pos] = v;
        li[pos] = i;
        if (cnt == k) thr = lv[k - 1];
    }
    int ptr = 0;
    for (int t = 0; t < k; ++t) {
        float v = (ptr < cnt) ? lv[ptr] : -1e38f;
        int ix = (ptr < cnt) ? li[ptr] : -1;
        s_val[tid] = v;
        s_idx[tid] = ix;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st && s_val[tid + st] > s_val[tid]) {
                s_val[tid] = s_val[tid + st];
                s_idx[tid] = s_idx[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) { top_v[t] = s_val[0]; top_i[t] = s_idx[0]; }
        __syncthreads();
        if (ptr < cnt && lv[ptr] == top_v[t] && li[ptr] == top_i[t]) ptr++;
        __syncthreads();
    }
    if (tid < k) {
        out_v[blockIdx.x * kCandK + tid] = top_v[tid];
        out_i[blockIdx.x * kCandK + tid] = top_i[tid];
    }
}

// Second pass: merge the block candidates, then do top-k / top-p sampling.
__global__ void k_topk_merge(const float* __restrict__ cand_v, const int* __restrict__ cand_i,
                             int total, int k, float inv_t, float top_p, float rand_u,
                             int* __restrict__ out_idx) {
    constexpr int KMAX = kCandK;
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ float top_v[KMAX];
    __shared__ int top_i[KMAX];
    const int tid = threadIdx.x;
    float lv[KMAX];
    int li[KMAX];
    int cnt = 0;
    float thr = -1e38f;
    for (int i = tid; i < total; i += blockDim.x) {
        float v = cand_v[i];
        int ix = cand_i[i];
        if (ix < 0) continue;
        if (cnt == k && v <= thr) continue;
        int pos = (cnt < k) ? cnt : (k - 1);
        if (cnt < k) cnt++;
        while (pos > 0 && lv[pos - 1] < v) {
            lv[pos] = lv[pos - 1];
            li[pos] = li[pos - 1];
            pos--;
        }
        lv[pos] = v;
        li[pos] = ix;
        if (cnt == k) thr = lv[k - 1];
    }
    int ptr = 0;
    for (int t = 0; t < k; ++t) {
        float v = (ptr < cnt) ? lv[ptr] : -1e38f;
        int ix = (ptr < cnt) ? li[ptr] : -1;
        s_val[tid] = v;
        s_idx[tid] = ix;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st && s_val[tid + st] > s_val[tid]) {
                s_val[tid] = s_val[tid + st];
                s_idx[tid] = s_idx[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) { top_v[t] = s_val[0]; top_i[t] = s_idx[0]; }
        __syncthreads();
        if (ptr < cnt && lv[ptr] == top_v[t] && li[ptr] == top_i[t]) ptr++;
        __syncthreads();
    }
    if (tid == 0) {
        if (k == 1) { *out_idx = top_i[0]; return; }
        float probs[KMAX];
        float mx = top_v[0] * inv_t;
        float sum = 0.0f;
        for (int t = 0; t < k; ++t) {
            probs[t] = __expf(top_v[t] * inv_t - mx);
            sum += probs[t];
        }
        float inv = 1.0f / (sum > 0.0f ? sum : 1.0f);
        float cum = 0.0f;
        int keep = k;
        for (int t = 0; t < k; ++t) {
            probs[t] *= inv;
            cum += probs[t];
            if (cum >= top_p) { keep = t + 1; break; }
        }
        float norm = 0.0f;
        for (int t = 0; t < keep; ++t) norm += probs[t];
        float target = rand_u * norm;
        float acc = 0.0f;
        int choice = top_i[0];
        for (int t = 0; t < keep; ++t) {
            acc += probs[t];
            if (acc >= target) { choice = top_i[t]; break; }
        }
        *out_idx = choice;
    }
}

void sample_topk_topp(
    float* logits, int n, float temperature, int top_k, float top_p,
    float rand_u, int* out_idx, float* work_v, int* work_i, cudaStream_t s) {
    if (temperature <= 1e-4f) {
        k_argmax<<<1, 256, 0, s>>>(logits, n, out_idx);
        return;
    }
    int k = top_k;
    if (k > kCandK) k = kCandK;
    if (k > n) k = n;
    if (k < 1) k = 1;
    k_topk_partial<<<kCandBlocks, 256, 0, s>>>(logits, n, k, work_v, work_i);
    k_topk_merge<<<1, 256, 0, s>>>(work_v, work_i, kCandBlocks * kCandK, k, 1.0f / temperature, top_p, rand_u, out_idx);
}

// ---------------------------------------------------------------------------
// Batched quantize + quantized GEMV for prompt blocks (item: batched prefill).
// T activation rows share each weight block, cutting weight memory traffic by T.
// ---------------------------------------------------------------------------
constexpr int kMaxGemvBatch = 16;

__global__ void k_xquant_batch(const float* __restrict__ x, int nb, int cols,
                               int8_t* __restrict__ xq, float* __restrict__ dx) {
    int idx = blockIdx.x;
    int t = idx / nb;
    int b = idx % nb;
    int lane = threadIdx.x & 31;
    float v = x[static_cast<size_t>(t) * cols + b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, o));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float d = amax / 127.0f;
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    xq[static_cast<size_t>(t) * cols + b * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) dx[static_cast<size_t>(t) * nb + b] = d;
}

void quantize_x_q8_batch(const float* x, int cols, int T, int8_t* xq, float* dx, cudaStream_t s) {
    if (T <= 0) return;
    int nb = cols / 32;
    k_xquant_batch<<<T * nb, 32, 0, s>>>(x, nb, cols, xq, dx);
}

__global__ void k_q8_dp4a_gemv_batch(
    const BlockQ8_0* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ dx,
    float* __restrict__ y, int rows, int nb_per_row, int T) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ8_0* wrow = W + static_cast<size_t>(row) * nb_per_row;
    float acc[kMaxGemvBatch];
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        const BlockQ8_0& blk = wrow[b];
        const uint8_t* q = reinterpret_cast<const uint8_t*>(blk.qs);
        uint32_t w[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(q + 4 * i);
            w[i] = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);
        }
        float bd = fp16_bits_to_f32(blk.d);
        for (int t = 0; t < T; ++t) {
            const int8_t* xt = xq + static_cast<size_t>(t) * nb_per_row * 32 + b * 32;
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(xt);
            int ia = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ia = __dp4a(static_cast<int>(w[i]), static_cast<int>(xw[i]), ia);
            acc[t] += static_cast<float>(ia) * dx[static_cast<size_t>(t) * nb_per_row + b] * bd;
        }
    }
    for (int t = 0; t < T; ++t) {
        float a = warp_reduce_sum(acc[t]);
        if (lane == 0) y[static_cast<size_t>(t) * rows + row] = a;
    }
}

void q8_0_gemv_xq_batch(const BlockQ8_0* W, const int8_t* xq, const float* dx, float* y,
                        int rows, int cols, int T, cudaStream_t s) {
    if (T <= 0) return;
    int blocks = (rows + 3) / 4;
    k_q8_dp4a_gemv_batch<<<blocks, 128, 0, s>>>(W, xq, dx, y, rows, cols / 32, T);
}

__global__ void k_q4_dp4a_gemv_batch(
    const BlockQ4_G32* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ dx,
    float* __restrict__ y, int rows, int nb_per_row, int T) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;
    const BlockQ4_G32* wrow = W + static_cast<size_t>(row) * nb_per_row;
    float acc[kMaxGemvBatch];
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int b = lane; b < nb_per_row; b += 32) {
        const BlockQ4_G32& blk = wrow[b];
        const uint8_t* q = blk.qs;
        uint32_t pw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) pw[i] = q4_pack_signed_pair(q[2 * i], q[2 * i + 1]);
        float bd = fp16_bits_to_f32(blk.d);
        for (int t = 0; t < T; ++t) {
            const int8_t* xt = xq + static_cast<size_t>(t) * nb_per_row * 32 + b * 32;
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(xt);
            int ia = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ia = __dp4a(static_cast<int>(pw[i]), static_cast<int>(xw[i]), ia);
            acc[t] += static_cast<float>(ia) * dx[static_cast<size_t>(t) * nb_per_row + b] * bd;
        }
    }
    for (int t = 0; t < T; ++t) {
        float a = warp_reduce_sum(acc[t]);
        if (lane == 0) y[static_cast<size_t>(t) * rows + row] = a;
    }
}

void q4_g32_gemv_xq_batch(const BlockQ4_G32* W, const int8_t* xq, const float* dx, float* y,
                          int rows, int cols, int T, cudaStream_t s) {
    if (T <= 0) return;
    int blocks = (rows + 3) / 4;
    k_q4_dp4a_gemv_batch<<<blocks, 128, 0, s>>>(W, xq, dx, y, rows, cols / 32, T);
}

bool self_test_batched_gemv(int T, std::string* err) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        cudaGetLastError();
        return true; // no GPU: nothing to test
    }
    if (T < 1 || T > kMaxGemvBatch) {
        if (err) *err = "T out of range";
        return false;
    }
    const int rows = 37, cols = 64;
    const int nb = cols / 32;
    auto fail = [&](const char* what) -> bool {
        if (err) *err = what;
        cudaGetLastError();
        return false;
    };
    uint64_t seed = 0x123456789ABCDEF0ULL;
    auto rnd = [&]() -> float {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<int32_t>(seed >> 33)) / 2147483648.0f;
    };
    std::vector<float> h_x(static_cast<size_t>(T) * cols);
    for (float& v : h_x) v = rnd();
    std::vector<BlockQ8_0> h_q8(static_cast<size_t>(rows) * nb);
    std::vector<BlockQ4_G32> h_q4(static_cast<size_t>(rows) * nb);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            float src[32];
            for (int i = 0; i < 32; ++i) src[i] = rnd() * 0.5f;
            quantize_block_q8_0(src, h_q8[static_cast<size_t>(r) * nb + b]);
            quantize_block_q4_g32(src, h_q4[static_cast<size_t>(r) * nb + b], true);
        }
    }
    BlockQ8_0* d_q8 = nullptr; BlockQ4_G32* d_q4 = nullptr;
    float* d_x = nullptr; int8_t* d_xq = nullptr; float* d_dx = nullptr;
    float* d_yb8 = nullptr; float* d_yr8 = nullptr; float* d_yb4 = nullptr; float* d_yr4 = nullptr;
    const size_t xq_bytes = static_cast<size_t>(T) * cols;
    const size_t dx_count = static_cast<size_t>(T) * nb;
    const size_t y_count = static_cast<size_t>(T) * rows;
    bool ok = true;
    ok = ok && cudaMalloc(&d_q8, h_q8.size() * sizeof(BlockQ8_0)) == cudaSuccess;
    ok = ok && cudaMalloc(&d_q4, h_q4.size() * sizeof(BlockQ4_G32)) == cudaSuccess;
    ok = ok && cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(&d_xq, xq_bytes) == cudaSuccess;
    ok = ok && cudaMalloc(&d_dx, dx_count * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(&d_yb8, y_count * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(&d_yr8, y_count * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(&d_yb4, y_count * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(&d_yr4, y_count * sizeof(float)) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpy(d_q8, h_q8.data(), h_q8.size() * sizeof(BlockQ8_0), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_q4, h_q4.data(), h_q4.size() * sizeof(BlockQ4_G32), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        quantize_x_q8_batch(d_x, cols, T, d_xq, d_dx, 0);
        q8_0_gemv_xq_batch(d_q8, d_xq, d_dx, d_yb8, rows, cols, T, 0);
        q4_g32_gemv_xq_batch(d_q4, d_xq, d_dx, d_yb4, rows, cols, T, 0);
        for (int t = 0; t < T; ++t) {
            const int8_t* xqt = d_xq + static_cast<size_t>(t) * cols;
            const float* dxt = d_dx + static_cast<size_t>(t) * nb;
            q8_0_gemv_xq(d_q8, xqt, dxt, d_yr8 + static_cast<size_t>(t) * rows, rows, cols, 0);
            q4_g32_gemv_xq(d_q4, xqt, dxt, d_yr4 + static_cast<size_t>(t) * rows, rows, cols, 0);
        }
        ok = cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) {
        std::vector<float> yb8(y_count), yr8(y_count), yb4(y_count), yr4(y_count);
        ok = cudaMemcpy(yb8.data(), d_yb8, y_count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(yr8.data(), d_yr8, y_count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(yb4.data(), d_yb4, y_count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(yr4.data(), d_yr4, y_count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok) {
            for (size_t i = 0; i < y_count; ++i) {
                float a8 = std::fabs(yb8[i] - yr8[i]);
                float a4 = std::fabs(yb4[i] - yr4[i]);
                if (a8 > 1e-4f || a4 > 1e-4f) ok = false;
            }
            if (!ok) {
                if (err) *err = "batched GEMV differs from single-token GEMV";
            }
        }
    }
    if (d_q8) cudaFree(d_q8);
    if (d_q4) cudaFree(d_q4);
    if (d_x) cudaFree(d_x);
    if (d_xq) cudaFree(d_xq);
    if (d_dx) cudaFree(d_dx);
    if (d_yb8) cudaFree(d_yb8);
    if (d_yr8) cudaFree(d_yr8);
    if (d_yb4) cudaFree(d_yb4);
    if (d_yr4) cudaFree(d_yr4);
    if (!ok && (err == nullptr || err->empty())) fail("batched GEMV self-test CUDA error");
    return ok;
}

// ---------------------------------------------------------------------------
// Batched gate/up, f32 GEMV and grouped experts for chunked prompt prefill (T <= 8).
// ---------------------------------------------------------------------------
__global__ void k_q4_dp4a_gate_up2_batch(
    const BlockQ4_G32* __restrict__ W_gate, const BlockQ4_G32* __restrict__ W_up,
    const int8_t* __restrict__ xq, const float* __restrict__ dx,
    float* __restrict__ out_inter, int inter, int nb_per_row, int T) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= inter) return;
    const BlockQ4_G32* g_row = W_gate + static_cast<size_t>(row) * nb_per_row;
    const BlockQ4_G32* u_row = W_up + static_cast<size_t>(row) * nb_per_row;
    float ga[kPromptBatchMax], ua[kPromptBatchMax];
    for (int t = 0; t < kPromptBatchMax; ++t) { ga[t] = 0.0f; ua[t] = 0.0f; }
    for (int b = lane; b < nb_per_row; b += 32) {
        const uint8_t* qg = g_row[b].qs;
        const uint8_t* qu = u_row[b].qs;
        uint32_t pg[8], pu[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            pg[i] = q4_pack_signed_pair(qg[2 * i], qg[2 * i + 1]);
            pu[i] = q4_pack_signed_pair(qu[2 * i], qu[2 * i + 1]);
        }
        float dg = fp16_bits_to_f32(g_row[b].d);
        float du = fp16_bits_to_f32(u_row[b].d);
        for (int t = 0; t < T; ++t) {
            const int8_t* xt = xq + static_cast<size_t>(t) * nb_per_row * 32 + b * 32;
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(xt);
            int ig = 0, iu = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ig = __dp4a(static_cast<int>(pg[i]), static_cast<int>(xw[i]), ig);
                iu = __dp4a(static_cast<int>(pu[i]), static_cast<int>(xw[i]), iu);
            }
            float xd = dx[static_cast<size_t>(t) * nb_per_row + b];
            ga[t] += static_cast<float>(ig) * xd * dg;
            ua[t] += static_cast<float>(iu) * xd * du;
        }
    }
    for (int t = 0; t < T; ++t) {
        float g = warp_reduce_sum(ga[t]);
        float u = warp_reduce_sum(ua[t]);
        if (lane == 0) out_inter[static_cast<size_t>(t) * inter + row] = silu_f(g) * u;
    }
}

void q4_g32_gate_up_silu2_xq_batch(const BlockQ4_G32* W_gate, const BlockQ4_G32* W_up,
                                   const int8_t* xq, const float* dx, float* out_inter,
                                   int inter, int cols, int T, cudaStream_t s) {
    if (T <= 0) return;
    int blocks = (inter + 3) / 4;
    k_q4_dp4a_gate_up2_batch<<<blocks, 128, 0, s>>>(W_gate, W_up, xq, dx, out_inter, inter, cols / 32, T);
}

__global__ void k_f32_gemv_batch(const float* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int rows, int cols, int T) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* wr = W + static_cast<size_t>(row) * cols;
    float acc[kPromptBatchMax];
    for (int t = 0; t < kPromptBatchMax; ++t) acc[t] = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        float w = wr[c];
        for (int t = 0; t < T; ++t) acc[t] += w * x[static_cast<size_t>(t) * cols + c];
    }
    for (int t = 0; t < T; ++t) {
        float a = warp_reduce_sum(acc[t]);
        if (lane == 0) y[static_cast<size_t>(t) * rows + row] = a;
    }
}

void f32_gemv_batch(const float* W, const float* x, float* y, int rows, int cols, int T, cudaStream_t s) {
    if (T <= 0) return;
    int blocks = (rows + 3) / 4;
    k_f32_gemv_batch<<<blocks, 128, 0, s>>>(W, x, y, rows, cols, T);
}

// Grouped routed experts for T tokens: each unique expert weight block is read once
// and used for all assigned tokens (CSR groups over assignments).
__global__ void k_q4_experts_gate_up_batch(
    const uint8_t* const* __restrict__ exp_ptrs, const int* __restrict__ csr_off,
    const int* __restrict__ assign_tok, int n_exp,
    const int8_t* __restrict__ xq_batch, const float* __restrict__ dx_batch,
    float* __restrict__ inter_all, int inter, int nb_tok) {
    int per_exp = (inter + 3) / 4;
    int u = blockIdx.x / per_exp;
    if (u >= n_exp) return;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x % per_exp) * 4 + (threadIdx.x >> 5);
    if (row >= inter) return;
    const BlockQ4_G32* W_gu = reinterpret_cast<const BlockQ4_G32*>(exp_ptrs[u]);
    const BlockQ4_G32* g_row = W_gu + static_cast<size_t>(row) * nb_tok;
    const BlockQ4_G32* u_row = W_gu + static_cast<size_t>(row + inter) * nb_tok;
    int j0 = csr_off[u];
    int nj = csr_off[u + 1] - j0;
    if (nj > kPromptBatchMax) nj = kPromptBatchMax;
    float ga[kPromptBatchMax], ua[kPromptBatchMax];
    for (int jj = 0; jj < kPromptBatchMax; ++jj) { ga[jj] = 0.0f; ua[jj] = 0.0f; }
    for (int b = lane; b < nb_tok; b += 32) {
        const uint8_t* qg = g_row[b].qs;
        const uint8_t* qu = u_row[b].qs;
        uint32_t pg[8], pu[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            pg[i] = q4_pack_signed_pair(qg[2 * i], qg[2 * i + 1]);
            pu[i] = q4_pack_signed_pair(qu[2 * i], qu[2 * i + 1]);
        }
        float dg = fp16_bits_to_f32(g_row[b].d);
        float du = fp16_bits_to_f32(u_row[b].d);
        for (int jj = 0; jj < nj; ++jj) {
            int t = assign_tok[j0 + jj];
            const int8_t* xt = xq_batch + static_cast<size_t>(t) * nb_tok * 32 + b * 32;
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(xt);
            int ig = 0, iu = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ig = __dp4a(static_cast<int>(pg[i]), static_cast<int>(xw[i]), ig);
                iu = __dp4a(static_cast<int>(pu[i]), static_cast<int>(xw[i]), iu);
            }
            float xd = dx_batch[static_cast<size_t>(t) * nb_tok + b];
            ga[jj] += static_cast<float>(ig) * xd * dg;
            ua[jj] += static_cast<float>(iu) * xd * du;
        }
    }
    for (int jj = 0; jj < nj; ++jj) {
        float g = warp_reduce_sum(ga[jj]);
        float u = warp_reduce_sum(ua[jj]);
        if (lane == 0) inter_all[static_cast<size_t>(j0 + jj) * inter + row] = silu_f(g) * u;
    }
}

void q4_g32_experts_gate_up_xq_batch(const uint8_t* const* exp_ptrs, const int* csr_off,
        const int* assign_tok, int n_exp, const int8_t* xq_batch, const float* dx_batch,
        float* inter_all, int inter, int cols, cudaStream_t s) {
    if (n_exp <= 0) return;
    int per_exp = (inter + 3) / 4;
    k_q4_experts_gate_up_batch<<<n_exp * per_exp, 128, 0, s>>>(
        exp_ptrs, csr_off, assign_tok, n_exp, xq_batch, dx_batch, inter_all, inter, cols / 32);
}

__global__ void k_q4_experts_down_batch(
    const uint8_t* const* __restrict__ exp_ptrs, const int* __restrict__ csr_off,
    const int* __restrict__ assign_tok, const float* __restrict__ assign_w,
    int n_exp, const int8_t* __restrict__ xq_inter, const float* __restrict__ dx_inter,
    float* __restrict__ moe_out, int hidden, int inter, int nb_mid) {
    int per_exp = (hidden + 3) / 4;
    int u = blockIdx.x / per_exp;
    if (u >= n_exp) return;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x % per_exp) * 4 + (threadIdx.x >> 5);
    if (row >= hidden) return;
    const BlockQ4_G32* W_dn = reinterpret_cast<const BlockQ4_G32*>(exp_ptrs[u] + kQ4GateUpBytes);
    const BlockQ4_G32* d_row = W_dn + static_cast<size_t>(row) * nb_mid;
    int j0 = csr_off[u];
    int nj = csr_off[u + 1] - j0;
    if (nj > kPromptBatchMax) nj = kPromptBatchMax;
    float acc[kPromptBatchMax];
    for (int jj = 0; jj < kPromptBatchMax; ++jj) acc[jj] = 0.0f;
    for (int b = lane; b < nb_mid; b += 32) {
        const uint8_t* q = d_row[b].qs;
        uint32_t pw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) pw[i] = q4_pack_signed_pair(q[2 * i], q[2 * i + 1]);
        float bd = fp16_bits_to_f32(d_row[b].d);
        for (int jj = 0; jj < nj; ++jj) {
            int j = j0 + jj;
            const int8_t* xt = xq_inter + static_cast<size_t>(j) * nb_mid * 32 + b * 32;
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(xt);
            int ia = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ia = __dp4a(static_cast<int>(pw[i]), static_cast<int>(xw[i]), ia);
            acc[jj] += static_cast<float>(ia) * dx_inter[static_cast<size_t>(j) * nb_mid + b] * bd;
        }
    }
    for (int jj = 0; jj < nj; ++jj) {
        float sum = warp_reduce_sum(acc[jj]);
        if (lane == 0) {
            int j = j0 + jj;
            int t = assign_tok[j];
            atomicAdd(&moe_out[static_cast<size_t>(t) * hidden + row], sum * assign_w[j]);
        }
    }
}

void q4_g32_experts_down_xq_batch(const uint8_t* const* exp_ptrs, const int* csr_off,
        const int* assign_tok, const float* assign_w, int n_exp, const int8_t* xq_inter,
        const float* dx_inter, float* moe_out, int hidden, int inter, cudaStream_t s) {
    if (n_exp <= 0) return;
    int per_exp = (hidden + 3) / 4;
    k_q4_experts_down_batch<<<n_exp * per_exp, 128, 0, s>>>(
        exp_ptrs, csr_off, assign_tok, assign_w, n_exp, xq_inter, dx_inter, moe_out, hidden, inter, inter / 32);
}

__global__ void k_mask_logits_grammar(float* __restrict__ logits, const uint8_t* __restrict__ allowed, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !allowed[i]) logits[i] = -1e30f;
}

void mask_logits_grammar(float* logits, const uint8_t* allowed, int n, cudaStream_t s) {
    int blocks = (n + 255) / 256;
    k_mask_logits_grammar<<<blocks, 256, 0, s>>>(logits, allowed, n);
}

} // namespace cu
} // namespace agnes
