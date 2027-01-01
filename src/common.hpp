#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace agnes {

// ---------------------------------------------------------------------------
// Agnes-3.1-Flash Architecture Constants (verified against config.json & shards)
// ---------------------------------------------------------------------------
constexpr int kVocabSize = 248320;
constexpr int kHiddenSize = 2048;
constexpr int kNumLogicalLayers = 48;
constexpr int kNumPhysicalLayers = 40; // Layers 16-27 share 4 physical slots (16..19)
constexpr int kHcCount = 4;
constexpr int kHcHiddenSize = kHcCount * kHiddenSize; // 8192
constexpr int kHcLowRank = 256;
constexpr float kRmsNormEps = 1e-6f;

// Shared damped recurrent block (layers 16..27 = 3 passes over physical slots 16..19)
constexpr int kSharedBlockStart = 16;
constexpr int kSharedBlockPeriod = 4;
constexpr int kSharedBlockPasses = 3;
constexpr int kSharedBlockEnd = kSharedBlockStart + kSharedBlockPeriod * kSharedBlockPasses; // 28

// Gated DeltaNet (3:1 linear attention layers)
constexpr int kLinearNumKHeads = 16;
constexpr int kLinearNumVHeads = 32;
constexpr int kLinearHeadKDim = 128;
constexpr int kLinearHeadVDim = 128;
constexpr int kLinearKeyDim = kLinearNumKHeads * kLinearHeadKDim;     // 2048
constexpr int kLinearValDim = kLinearNumVHeads * kLinearHeadVDim;     // 4096
constexpr int kLinearConvDim = kLinearKeyDim * 2 + kLinearValDim;     // 8192
constexpr int kLinearConvKernel = 4;

// Sparse Global Attention (QSA) (every 4th layer: 3, 7, 11, ..., 47)
constexpr int kAttnNumQHeads = 16;
constexpr int kAttnNumKVHeads = 2;
constexpr int kAttnHeadDim = 256;
constexpr int kAttnQDim = kAttnNumQHeads * kAttnHeadDim;     // 4096 (q_proj outputs 2x = 8192 with gate)
constexpr int kAttnKVDim = kAttnNumKVHeads * kAttnHeadDim;   // 512
constexpr int kAttnRotaryDim = 64;                           // partial_rotary_factor = 0.25
constexpr float kRopeTheta = 10000000.0f;
constexpr int kIndexerNHeads = 4;
constexpr int kIndexerKVHeads = 1;
constexpr int kIndexerHeadDim = 128;
constexpr int kIndexerBudget = 2048;
constexpr int kIndexerCompressRatio = 4;
constexpr int kMaxPositionEmbeddings = 1048576;

// Sparse MoE
constexpr int kNumExperts = 256;
constexpr int kNumExpertsPerTok = 8;
constexpr int kMoeIntermediate = 512;
constexpr int kSharedIntermediate = 512;
constexpr int kExpertGateUpRows = 2 * kMoeIntermediate; // 1024
constexpr int kExpertGateUpCols = kHiddenSize;          // 2048
constexpr int kExpertDownRows = kHiddenSize;            // 2048
constexpr int kExpertDownCols = kMoeIntermediate;       // 512
constexpr int kExpertTotalParams = kExpertGateUpRows * kExpertGateUpCols + kExpertDownRows * kExpertDownCols; // 3,145,728

// PLE / N-gram (layer_id=2 -> logical layer 1)
constexpr int kPleLayerIdx = 1;
constexpr int kPleEmbedDim = 2048;
constexpr int kPleConvKernel = 4;
constexpr int kNgramSize = 3;
constexpr int kNgramHeadsPerOrder = 8;
constexpr int kNgramNumHeads = (kNgramSize - 1) * kNgramHeadsPerOrder; // 16
constexpr int kNgramHeadDim = kPleEmbedDim / kNgramNumHeads;           // 128
constexpr int kPleConvDilation = kNgramSize;                           // 3
constexpr int kPleConvStateLen = (kPleConvKernel - 1) * kPleConvDilation; // 9
constexpr int kNgramSplitParts = 128;
constexpr int64_t kNgramShardRows = 1250028;
constexpr int64_t kNgramTotalRows = kNgramSplitParts * kNgramShardRows; // 160,003,584

// Vision encoder (27-layer ViT)
constexpr int kVisDepth = 27;
constexpr int kVisHidden = 1152;
constexpr int kVisIntermediate = 4304;
constexpr int kVisNumHeads = 16;
constexpr int kVisHeadDim = kVisHidden / kVisNumHeads; // 72
constexpr int kVisPatchSize = 16;
constexpr int kVisTemporalPatch = 2;
constexpr int kVisSpatialMerge = 2;
constexpr int kVisNumPosEmbed = 2304; // 48x48
constexpr int kVisOutHidden = 2048;

// Special token IDs (verified from tokenizer_config.json & config.json)
constexpr int kTokEndOfText = 248044;
constexpr int kTokImStart = 248045;
constexpr int kTokImEnd = 248046;
constexpr int kTokVisionStart = 248053;
constexpr int kTokVisionEnd = 248054;
constexpr int kTokImagePad = 248056;
constexpr int kTokVideoPad = 248057;
constexpr int kTokToolCallOpen = 248058;
constexpr int kTokToolCallClose = 248059;
constexpr int kTokThinkOpen = 248068;
constexpr int kTokThinkClose = 248069;

// Logical layer (0..47) -> physical weight slot (0..39)
inline constexpr int logical_to_physical(int logical) {
    if (logical < kSharedBlockStart) return logical;                     // 0..15 -> 0..15
    if (logical < kSharedBlockEnd) {
        return kSharedBlockStart + ((logical - kSharedBlockStart) % kSharedBlockPeriod); // 16..27 -> 16..19
    }
    return logical - 8; // 28..47 -> 20..39
}

// Physical weight slot (0..39) -> canonical source layer index in checkpoint (0..19, 28..47)
inline constexpr int physical_to_ckpt_layer(int physical) {
    return (physical < 20) ? physical : (physical + 8);
}

inline constexpr bool is_sparse_attn_layer(int logical) {
    return (logical % 4) == 3;
}

inline constexpr bool physical_is_sparse_attn(int physical) {
    return (physical_to_ckpt_layer(physical) % 4) == 3;
}

// MTP uses physical slot index 40 inside expert tables / residency tracker
constexpr int kMtpPhysicalSlot = kNumPhysicalLayers; // 40
constexpr int kTotalExpertSlots = kNumPhysicalLayers + 1; // 41 (40 text + 1 MTP)

// Monotonic clock helper (microseconds)
inline uint64_t now_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

inline double now_ms() {
    return static_cast<double>(now_us()) * 1e-3;
}

// Read host MemTotal and MemAvailable in bytes from /proc/meminfo
struct HostMemInfo {
    uint64_t total_bytes = 0;
    uint64_t available_bytes = 0;
    uint64_t used_bytes = 0;
};

inline HostMemInfo query_host_mem() {
    HostMemInfo info;
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return info;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
            info.total_bytes = kb * 1024ULL;
        } else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            info.available_bytes = kb * 1024ULL;
        }
    }
    std::fclose(f);
    if (info.total_bytes >= info.available_bytes) {
        info.used_bytes = info.total_bytes - info.available_bytes;
    }
    return info;
}

} // namespace agnes
