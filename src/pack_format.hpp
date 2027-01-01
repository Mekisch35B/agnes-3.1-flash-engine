#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace agnes {

// Tensor storage dtype inside dense.bin / mtp_dense.bin / vision.bin
enum class PackDtype : uint32_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
    Q4_G32 = 3,
    I64 = 4,
};

struct PackTensorEntry {
    char name[128];
    uint64_t offset;     // byte offset within binary payload
    uint64_t nbytes;     // payload byte size
    uint32_t dtype;      // PackDtype
    uint32_t ndim;
    int64_t shape[4];
};

// Binary file magic for packed blobs
constexpr uint64_t kPackMagicDense   = 0x314B4150534E4741ULL; // "AGNSPAK1"
constexpr uint64_t kPackMagicExperts = 0x31505845534E4741ULL; // "AGNSEXP1"
constexpr uint64_t kPackMagicNgram   = 0x314D474E534E4741ULL; // "AGNSNGM1"

struct PackBlobHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_entries;
    uint64_t data_offset; // 4096-aligned start of tensor payload
    uint64_t total_bytes;
    uint64_t reserved[4];
};

struct ExpertBlobHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_slots;        // 41 (40 physical text layers + 1 MTP layer)
    uint32_t experts_per_slot; // 256
    uint32_t quant_type;       // 3 = Q4_G32
    uint64_t gate_up_bytes;    // kQ4GateUpBytes
    uint64_t down_bytes;       // kQ4DownBytes
    uint64_t expert_stride;    // kQ4ExpertBytes
    uint64_t data_offset;      // 4096
};

struct NgramBlobHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t row_dim;          // 128
    uint32_t row_bytes;        // 130 (RowQ8_NG)
    uint32_t num_parts;        // 128
    uint64_t total_rows;       // 160,003,584
    uint64_t data_offset;      // 4096
    int64_t layer_multipliers[3];
    int64_t head_offsets[16];
    int64_t head_vocab_sizes[16];
};

} // namespace agnes
