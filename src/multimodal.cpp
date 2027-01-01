#include "multimodal.hpp"
#include "common.hpp"

#include <algorithm>

namespace agnes {

void build_image_positions(const std::vector<int>& prompt_ids,
                           const std::vector<std::pair<int, int>>& img_merged_grids,
                           std::vector<int>& image_token_positions,
                           std::vector<std::array<int, 3>>& mrope_positions) {
    std::vector<int> pad_pos;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        if (prompt_ids[i] == kTokImagePad) pad_pos.push_back(static_cast<int>(i));
    }
    if (pad_pos.empty()) {
        image_token_positions.clear();
        mrope_positions.clear();
        return;
    }
    image_token_positions = pad_pos;
    mrope_positions.assign(prompt_ids.size(), std::array<int, 3>{0, 0, 0});

    int cur = 0;
    size_t pad_idx = 0, img_idx = 0;
    for (size_t i = 0; i < prompt_ids.size();) {
        if (pad_idx < pad_pos.size() && static_cast<int>(i) == pad_pos[pad_idx]) {
            int gh = 1, gw = 1;
            if (img_idx < img_merged_grids.size()) {
                gh = std::max(1, img_merged_grids[img_idx].first);
                gw = std::max(1, img_merged_grids[img_idx].second);
            }
            int avail = 0;
            while (i + static_cast<size_t>(avail) < prompt_ids.size() && avail < gh * gw &&
                   prompt_ids[i + static_cast<size_t>(avail)] == kTokImagePad) {
                ++avail;
            }
            if (avail == 0) {
                mrope_positions[i] = {cur, cur, cur};
                ++cur;
                ++i;
                continue;
            }
            for (int j = 0; j < avail; ++j) {
                mrope_positions[i + static_cast<size_t>(j)] = {cur, cur + j / gw, cur + j % gw};
            }
            cur += std::max(gh, gw);
            pad_idx += static_cast<size_t>(avail);
            img_idx++;
            i += static_cast<size_t>(avail);
            continue;
        }
        mrope_positions[i] = {cur, cur, cur};
        ++cur;
        ++i;
    }
}

uint64_t image_embed_signature(const std::vector<float>& embeds) {
    if (embeds.empty()) return 0;
    uint64_t h = 1469598103934665603ULL;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(embeds.data());
    size_t nb = embeds.size() * sizeof(float);
    for (size_t b = 0; b < nb; ++b) {
        h ^= bytes[b];
        h *= 1099511628211ULL;
    }
    return h ? h : 1;
}

} // namespace agnes
