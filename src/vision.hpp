#pragma once

#include "common.hpp"
#include "pack_format.hpp"
#include "quant.hpp"

#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace agnes {

struct VisionResult {
    int grid_t = 1;
    int grid_h = 0; // in patches (divisible by spatial_merge=2)
    int grid_w = 0;
    int num_merged_tokens = 0; // (grid_h/2) * (grid_w/2)
    std::vector<float> embeddings; // [num_merged_tokens * kVisOutHidden]
};

// On-demand 27-layer ViT encoder for Agnes-3.1-Flash.
// Loaded only when an image arrives so zero VRAM/RAM is wasted during pure text decode.
class VisionEncoder {
public:
    bool init(const std::string& vision_bin_path, std::string* err = nullptr);
    bool encode_data_uri(const std::string& data_uri, VisionResult& out, std::string* err = nullptr);
    void unload(); // free loaded weight buffers to reclaim host RAM
    bool is_ready() const { return !path_.empty(); }

private:
    struct ImageCacheEntry {
        std::string uri;
        VisionResult result;
        uint64_t stamp = 0;
    };
    mutable std::recursive_mutex mu_;
    std::string path_;
    bool loaded_ = false;
    std::unordered_map<std::string, PackTensorEntry> entries_;
    std::vector<uint8_t> blob_;
    // Small LRU cache of encoded images. A chat that keeps an image in its history
    // sends the same image again on every turn; re-encoding it is the biggest delay.
    std::vector<ImageCacheEntry> image_cache_;
    uint64_t cache_tick_ = 1;
    static constexpr size_t kImageCacheMax = 16;

    bool ensure_loaded(std::string* err);
    const float* get_f32(const std::string& name) const;
    const BlockQ8_0* get_q8(const std::string& name) const;
    static void matmul_q8_f32(const BlockQ8_0* W, const float* x, const float* b, float* y, int seq, int out_d, int in_d);
    static void layernorm(const float* x, const float* w, const float* b, float* y, int seq, int d, float eps = 1e-6f);
    static void parallel_for_range(int n, const std::function<void(int, int)>& fn);
    static void decode_and_preprocess_image(const std::string& data_uri, std::vector<float>& patches, int& gh, int& gw, std::string* err);
};

} // namespace agnes
