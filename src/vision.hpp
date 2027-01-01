#pragma once

#include "common.hpp"
#include "pack_format.hpp"
#include "quant.hpp"

#include <atomic>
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
    void clear_cache(); // drop cached image embeddings
    bool is_ready() const { return !path_.empty(); }
    bool is_loaded() const { return loaded_.load(); }
    size_t cached_images() const { std::lock_guard<std::recursive_mutex> lk(mu_); return image_cache_.size(); }
    uint64_t images_encoded() const { return images_encoded_.load(); }
    uint64_t image_cache_hits() const { return image_cache_hits_.load(); }
    double last_encode_ms() const { return last_encode_ms_.load(); }
    size_t weights_bytes() const { return static_cast<size_t>(weights_bytes_.load()); }
    // Decode and resize an image (python3 + Pillow). Returns raw RGB pixels and
    // the patch grid (gh, gw). Public so unit tests can check it without weights.
    static bool decode_image_rgb(const std::string& data_uri, std::vector<uint8_t>& rgb,
                                 int& gh, int& gw, std::string* err = nullptr);

private:
    struct ImageCacheEntry {
        std::string uri;
        uint64_t pixel_hash = 0;
        VisionResult result;
        uint64_t stamp = 0;
    };
    mutable std::recursive_mutex mu_;
    std::string path_;
    std::atomic<bool> loaded_{false};
    std::unordered_map<std::string, PackTensorEntry> entries_;
    std::vector<uint8_t> blob_;
    // Small LRU cache of encoded images. A chat that keeps an image in its history
    // sends the same image again on every turn; re-encoding it is the biggest delay.
    // Entries match by URI string first and by decoded pixel hash second, so a
    // re-encoded copy of the same picture still gets a hit.
    std::vector<ImageCacheEntry> image_cache_;
    uint64_t cache_tick_ = 1;
    static constexpr size_t kImageCacheMax = 16;
    std::atomic<uint64_t> images_encoded_{0};
    std::atomic<uint64_t> image_cache_hits_{0};
    std::atomic<double> last_encode_ms_{0.0};
    std::atomic<uint64_t> weights_bytes_{0};

    bool ensure_loaded(std::string* err);
    const float* get_f32(const std::string& name) const;
    const BlockQ8_0* get_q8(const std::string& name) const;
    static void matmul_q8_f32(const BlockQ8_0* W, const float* x, const float* b, float* y, int seq, int out_d, int in_d);
    static void layernorm(const float* x, const float* w, const float* b, float* y, int seq, int d, float eps = 1e-6f);
    static void parallel_for_range(int n, const std::function<void(int, int)>& fn);
    static void preprocess_rgb(const std::vector<uint8_t>& rgb, int gh, int gw, std::vector<float>& patches);
};

} // namespace agnes
