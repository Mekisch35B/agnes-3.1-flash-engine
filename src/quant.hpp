#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace agnes {

// ---------------------------------------------------------------------------
// FP16 / BF16 <-> FP32 conversion helpers (CPU, branchless/fast)
// ---------------------------------------------------------------------------
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > (1u << (shift - 1u)) || (rem == (1u << (shift - 1u)) && (half_mant & 1u))) {
            half_mant++;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant++;
        if (half_mant == 1024u) {
            half_mant = 0;
            exp++;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// Quantization Block Formats (quality-first, SM89-friendly, 16-byte aligned)
// ---------------------------------------------------------------------------
// 1. Q8_0: 32 elements -> FP16 scale + 32 int8 (34 bytes/block = 8.5 bpw)
//    Used for sensitive dense matrices: DeltaNet, Sparse Attn, Shared Expert, HC mix, lm_head, Vision
struct BlockQ8_0 {
    uint16_t d;     // fp16 scale
    int8_t qs[32];  // [-127, 127]
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

// 2. Q4_G32: 32 elements -> FP16 scale + 16 bytes packed 4-bit (18 bytes/block = 4.5 bpw)
//    Symmetric int4 stored offset by +8 (raw nibble 0..15 -> value -8..7).
//    Calibrated with MSE-optimal scale search to avoid outlier collapse!
struct BlockQ4_G32 {
    uint16_t d;     // fp16 scale
    uint8_t qs[16]; // low nibble = elem 2*i, high nibble = elem 2*i+1 (val = nibble - 8)
};
static_assert(sizeof(BlockQ4_G32) == 18, "BlockQ4_G32 must be 18 bytes");

// 3. Q8_NG: 128 elements (one n-gram row) -> FP16 scale + 128 int8 (130 bytes/row = 8.125 bpw)
//    160M rows * 130 bytes = 20.8 GB total on SSD (vs 40.96 GB BF16).
//    Per-row 4-bit had ~11% rel-RMSE on the PLE table; int8 is ~0.65%.
struct RowQ8_NG {
    uint16_t d;
    int8_t qs[128];
};
static_assert(sizeof(RowQ8_NG) == 130, "RowQ8_NG must be 130 bytes");

// Single expert packed byte sizes (Q4_G32):
constexpr size_t kQ4GateUpBlocks = (1024ULL * 2048ULL) / 32ULL; // 65,536
constexpr size_t kQ4DownBlocks   = (2048ULL * 512ULL)  / 32ULL; // 32,768
constexpr size_t kQ4GateUpBytes  = kQ4GateUpBlocks * sizeof(BlockQ4_G32); // 1,179,648 (1.125 MiB)
constexpr size_t kQ4DownBytes    = kQ4DownBlocks   * sizeof(BlockQ4_G32); //   589,824 (0.5625 MiB)
constexpr size_t kQ4ExpertBytes  = kQ4GateUpBytes + kQ4DownBytes;         // 1,769,472 (1.6875 MiB)

// Quantize 32 FP32 values into Q8_0
inline void quantize_block_q8_0(const float* src, BlockQ8_0& dst) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    float d = amax / 127.0f;
    float id = d > 0.0f ? (1.0f / d) : 0.0f;
    dst.d = f32_to_fp16(d);
    for (int i = 0; i < 32; ++i) {
        int v = static_cast<int>(std::lrintf(src[i] * id));
        v = std::max(-127, std::min(127, v));
        dst.qs[i] = static_cast<int8_t>(v);
    }
}

// Quantize 32 BF16 values directly into Q8_0
inline void quantize_bf16_to_q8_0(const uint16_t* src, BlockQ8_0& dst) {
    float tmp[32];
    for (int i = 0; i < 32; ++i) tmp[i] = bf16_to_f32(src[i]);
    quantize_block_q8_0(tmp, dst);
}

// Quantize 32 FP32 values into Q4_G32 with MSE-optimal scale calibration (5-point search)
inline void quantize_block_q4_g32(const float* src, BlockQ4_G32& dst, bool calibrate_mse = true) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        dst.d = 0;
        std::memset(dst.qs, 0x88, 16); // nibble 8 -> 0
        return;
    }
    float best_d = amax / 7.0f;
    if (calibrate_mse) {
        static constexpr float kMults[5] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f};
        float best_err = 1e30f;
        for (float m : kMults) {
            float d = (amax * m) / 7.0f;
            float id = 1.0f / d;
            float err = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float q = std::nearbyint(src[i] * id);
                q = std::max(-8.0f, std::min(7.0f, q));
                float diff = src[i] - q * d;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_d = d;
            }
        }
    }
    // Round scale to FP16 first so nibbles are optimal for the actual stored scale!
    uint16_t dh = f32_to_fp16(best_d);
    float d = fp16_to_f32(dh);
    float id = d > 0.0f ? (1.0f / d) : 0.0f;
    dst.d = dh;
    for (int i = 0; i < 16; ++i) {
        int q0 = static_cast<int>(std::lrintf(src[2 * i] * id));
        int q1 = static_cast<int>(std::lrintf(src[2 * i + 1] * id));
        q0 = std::max(-8, std::min(7, q0)) + 8;
        q1 = std::max(-8, std::min(7, q1)) + 8;
        dst.qs[i] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
}

// Absmax-calibrated Q8_NG for 128-element n-gram row (160M rows).
inline void quantize_bf16_row_q8_ng(const uint16_t* src, RowQ8_NG& dst) {
    float tmp[128];
    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float v = bf16_to_f32(src[i]);
        tmp[i] = v;
        float a = std::fabs(v);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        dst.d = 0;
        std::memset(dst.qs, 0, 128);
        return;
    }
    uint16_t dh = f32_to_fp16(amax / 127.0f);
    float d = fp16_to_f32(dh);
    float id = d > 0.0f ? (1.0f / d) : 0.0f;
    dst.d = dh;
    for (int i = 0; i < 128; ++i) {
        int q = static_cast<int>(std::lrintf(tmp[i] * id));
        dst.qs[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
}

inline void dequantize_row_q8_ng(const RowQ8_NG& src, float* dst) {
    float d = fp16_to_f32(src.d);
    for (int i = 0; i < 128; ++i) dst[i] = static_cast<float>(src.qs[i]) * d;
}

inline void dequantize_q8_0(const BlockQ8_0* src, size_t n_elems, float* dst) {
    size_t nb = n_elems / 32;
    for (size_t b = 0; b < nb; ++b) {
        float d = fp16_to_f32(src[b].d);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = src[b].qs[i] * d;
    }
}

} // namespace agnes
