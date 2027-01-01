#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace agnes {

// Build the image token positions and the 3D M-RoPE positions (t, h, w) for a
// prompt that contains <|image_pad|> tokens. Text tokens use (p, p, p) and
// advance p by one. Each image block of HxW merged tokens uses (p, p + row,
// p + col) and advances p by max(H, W), matching AgnesMoeModel.get_rope_index.
void build_image_positions(const std::vector<int>& prompt_ids,
                           const std::vector<std::pair<int, int>>& img_merged_grids,
                           std::vector<int>& image_token_positions,
                           std::vector<std::array<int, 3>>& mrope_positions);

// Stable 64-bit hash of image embeddings; 0 means "no images".
uint64_t image_embed_signature(const std::vector<float>& embeds);

} // namespace agnes
