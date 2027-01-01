#include "residency.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace agnes {

ResidencyController::ResidencyController() {
    reset_profile();
}

void ResidencyController::set_capacity(int max_vram_experts) {
    std::lock_guard<std::mutex> lk(mu_);
    capacity_ = std::max(0, max_vram_experts);
    // Weighted quota: shared block slots 16..19 run 3 passes per token, MTP slot gets a share too.
    int total_w = 0;
    int w[kTotalExpertSlots] = {};
    for (int s = 0; s < kTotalExpertSlots; ++s) {
        bool shared = (s >= kSharedBlockStart && s < kSharedBlockStart + kSharedBlockPeriod);
        w[s] = shared ? kSharedBlockPasses : 1;
        total_w += w[s];
    }
    int used = 0;
    quota_.fill(0);
    if (total_w > 0 && capacity_ > 0) {
        for (int s = 0; s < kTotalExpertSlots; ++s) {
            quota_[s] = (capacity_ * w[s]) / total_w;
            used += quota_[s];
        }
        // Hand out the rounding remainder one slot at a time (shared slots first).
        int pass = 0;
        while (used < capacity_ && pass < capacity_) {
            for (int s = 0; s < kTotalExpertSlots && used < capacity_; ++s) {
                if (quota_[s] < kNumExperts) { quota_[s]++; used++; }
            }
            pass++;
        }
    }
}

void ResidencyController::reset_profile() {
    std::lock_guard<std::mutex> lk(mu_);
    for (int s = 0; s < kTotalExpertSlots; ++s) {
        count_[s].fill(0);
        ewma_[s].fill(0.0f);
        last_step_[s].fill(0);
        h2d_us_ewma_[s].fill(0.0f);
        recent_[s].fill(0);
        for (int e = 0; e < kNumExperts; ++e) {
            for (int c = 0; c < kCoactEntries; ++c) coact_[s][e][c] = CoactEdge{};
        }
    }
    step_ = 0;
    h2d_count_ = 0;
    h2d_us_sum_ = 0.0;
    pcie_stall_ms_total_ = 0.0;
    pcie_stall_ms_recent_ = 0.0;
    total_activations_.store(0);
    cache_hits_.store(0);
    cache_misses_.store(0);
    evictions_.store(0);
    prefetches_issued_.store(0);
    prefetches_hit_.store(0);
}

void ResidencyController::advance_step() {
    std::lock_guard<std::mutex> lk(mu_);
    step_++;
    pcie_stall_ms_recent_ *= 0.90;
    // Decay EWMA every step so cold experts drift down (~462-token half-life).
    for (int s = 0; s < kTotalExpertSlots; ++s) {
        for (int e = 0; e < kNumExperts; ++e) {
            ewma_[s][e] *= decay_factor_;
        }
    }
}

void ResidencyController::record_activations(
    int slot,
    const int* prev_topk,
    int prev_k,
    const int* topk,
    int k,
    const uint8_t* was_resident,
    bool is_prefetch_hit_mask_available,
    const uint8_t* was_prefetched,
    int prev_slot,
    bool count_recent) {
    if (slot < 0 || slot >= kTotalExpertSlots || !topk) return;
    std::lock_guard<std::mutex> lk(mu_);

    for (int i = 0; i < k; ++i) {
        int e = topk[i];
        if (e < 0 || e >= kNumExperts) continue;
        count_[slot][e]++;
        ewma_[slot][e] += ewma_alpha_;
        last_step_[slot][e] = step_ + 1; // 1-based so step 0 is a valid "seen" marker
        if (count_recent && recent_[slot][e] < 1000000u) recent_[slot][e]++;
        total_activations_.fetch_add(1, std::memory_order_relaxed);
        if (was_resident && was_resident[i]) {
            cache_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            cache_misses_.fetch_add(1, std::memory_order_relaxed);
        }
        if (is_prefetch_hit_mask_available && was_prefetched && was_prefetched[i]) {
            prefetches_hit_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Update layer-to-layer co-activation table from previous physical slot -> current slot
    // (caller passes the real previous physical slot; shared block 16-27 does not go 19->20)
    int pslot = (prev_slot >= 0) ? prev_slot : (slot - 1);
    if (prev_topk && prev_k > 0 && pslot >= 0 && pslot < kTotalExpertSlots) {
        int p_lim = std::min(prev_k, 4);
        int c_lim = std::min(k, 4);
        for (int pi = 0; pi < p_lim; ++pi) {
            int pe = prev_topk[pi];
            if (pe < 0 || pe >= kNumExperts) continue;
            auto& edges = coact_[pslot][pe];
            for (int ci = 0; ci < c_lim; ++ci) {
                int ce = topk[ci];
                if (ce < 0 || ce >= kNumExperts) continue;
                int found = -1;
                int min_idx = 0;
                uint16_t min_cnt = UINT16_MAX;
                for (int j = 0; j < kCoactEntries; ++j) {
                    if (edges[j].count > 0 && edges[j].next_exp == ce && edges[j].next_slot == slot) { found = j; break; }
                    if (edges[j].count < min_cnt) { min_cnt = edges[j].count; min_idx = j; }
                }
                if (found >= 0) {
                    if (edges[found].count < 65000) edges[found].count++;
                } else {
                    edges[min_idx].next_exp = static_cast<uint8_t>(ce);
                    edges[min_idx].next_slot = static_cast<uint8_t>(slot);
                    edges[min_idx].count = 1;
                }
            }
        }
    }
}

void ResidencyController::record_h2d_transfer(int slot, int exp, double h2d_us, bool stalled) {
    if (slot < 0 || slot >= kTotalExpertSlots || exp < 0 || exp >= kNumExperts) return;
    std::lock_guard<std::mutex> lk(mu_);
    float prev = h2d_us_ewma_[slot][exp];
    h2d_us_ewma_[slot][exp] = (prev == 0.0f) ? static_cast<float>(h2d_us)
                                             : (0.85f * prev + 0.15f * static_cast<float>(h2d_us));
    h2d_count_++;
    h2d_us_sum_ += h2d_us;
    if (stalled) {
        double ms = h2d_us * 1e-3;
        pcie_stall_ms_total_ += ms;
        pcie_stall_ms_recent_ += ms;
    }
}

void ResidencyController::record_prefetch_issued(int count) {
    if (count > 0) prefetches_issued_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
}

void ResidencyController::record_eviction(int count) {
    if (count > 0) evictions_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
}

void ResidencyController::mark_resident(int slot, int exp, bool resident) {
    if (slot < 0 || slot >= kTotalExpertSlots || exp < 0 || exp >= kNumExperts) return;
    std::lock_guard<std::mutex> lk(mu_);
    uint8_t v = resident ? 1 : 0;
    if (resident_[slot][exp] != v) {
        resident_[slot][exp] = v;
        resident_count_ += resident ? 1 : -1;
    }
}

bool ResidencyController::is_resident(int slot, int exp) const {
    if (slot < 0 || slot >= kTotalExpertSlots || exp < 0 || exp >= kNumExperts) return false;
    std::lock_guard<std::mutex> lk(mu_);
    return resident_[slot][exp] != 0;
}

double ResidencyController::compute_score(int slot, int exp) const {
    // Assumes caller holds mu_ or tolerates minor race during diagnostics
    float freq = ewma_[slot][exp];
    uint64_t now = step_ + 1;
    uint64_t age = (now >= last_step_[slot][exp]) ? (now - last_step_[slot][exp]) : 0;
    double recency = (last_step_[slot][exp] > 0) ? std::exp(-static_cast<double>(age) / 256.0) : 0.0;
    // Shared block leverage: slots 16..19 are executed 3x per forward pass!
    double pass_mult = (slot >= kSharedBlockStart && slot < kSharedBlockStart + kSharedBlockPeriod) ? 2.2 : 1.0;
    // Slight cost penalty if transfer latency is abnormally high (prevents thrashing slow experts)
    double cost_norm = std::min(1.0, static_cast<double>(h2d_us_ewma_[slot][exp]) / 500.0);
    // Warm-start tie-breaker using raw count log
    double cnt_bonus = 0.05 * std::log1p(static_cast<double>(count_[slot][exp]));
    return pass_mult * (freq * 4.0 + recency * 0.5 + cnt_bonus) - 0.15 * cost_norm;
}

std::vector<int> ResidencyController::predict_prefetch(
    int curr_slot, const int* curr_topk, int k, int next_slot, int max_prefetch) const {
    std::vector<int> out;
    if (curr_slot < 0 || curr_slot >= kTotalExpertSlots ||
        next_slot < 0 || next_slot >= kTotalExpertSlots || max_prefetch <= 0) {
        return out;
    }
    std::lock_guard<std::mutex> lk(mu_);

    std::array<float, kNumExperts> cand_score{};
    for (int i = 0; i < std::min(k, 4); ++i) {
        int ce = curr_topk[i];
        if (ce < 0 || ce >= kNumExperts) continue;
        for (const auto& edge : coact_[curr_slot][ce]) {
            if (edge.count == 0 || edge.next_slot != next_slot) continue;
            if (resident_[next_slot][edge.next_exp]) continue;
            cand_score[edge.next_exp] += static_cast<float>(edge.count) + ewma_[next_slot][edge.next_exp] * 10.0f;
        }
    }
    // Collect positive candidates
    std::vector<std::pair<float, int>> ranked;
    for (int e = 0; e < kNumExperts; ++e) {
        if (cand_score[e] > 0.0f && !resident_[next_slot][e]) {
            ranked.emplace_back(cand_score[e], e);
        }
    }
    // Fallback: top EWMA non-resident expert in next_slot
    if (ranked.empty()) {
        for (int e = 0; e < kNumExperts; ++e) {
            if (!resident_[next_slot][e] && ewma_[next_slot][e] > 0.0f) {
                ranked.emplace_back(ewma_[next_slot][e], e);
            }
        }
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < ranked.size() && static_cast<int>(i) < max_prefetch; ++i) {
        out.push_back(ranked[i].second);
    }
    return out;
}

std::vector<ExpertId> ResidencyController::rank_for_warmstart(int limit) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::pair<double, ExpertId>> all;
    all.reserve(kTotalExpertSlots * kNumExperts);
    for (int s = 0; s < kTotalExpertSlots; ++s) {
        bool shared = (s >= kSharedBlockStart && s < kSharedBlockStart + kSharedBlockPeriod);
        double pass_mult = shared ? 2.2 : 1.0;
        for (int e = 0; e < kNumExperts; ++e) {
            // Warm-start ranks by lifetime activation count (persisted across sessions,
            // never decayed), so long chats cannot erase general-purpose experts.
            double sc = pass_mult * std::log1p(static_cast<double>(count_[s][e]));
            // Cold-profile tie-break: spread evenly over all slots (round-robin by expert index),
            // shared slots slightly preferred so they get a bit more of the cache.
            if (sc == 0.0) sc = (shared ? 3.0 : 1.0) / (1.0 + e) * 1e-6 + (kNumExperts - e) * 1e-12;
            all.push_back({sc, ExpertId{static_cast<uint16_t>(s), static_cast<uint16_t>(e)}});
        }
    }
    std::partial_sort(all.begin(), all.begin() + std::min<size_t>(limit, all.size()), all.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<ExpertId> out;
    out.reserve(std::min<size_t>(limit, all.size()));
    for (size_t i = 0; i < all.size() && static_cast<int>(i) < limit; ++i) {
        out.push_back(all[i].second);
    }
    return out;
}

std::vector<SwapDecision> ResidencyController::compute_rebalance_swaps(int max_swaps, float min_gain) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<SwapDecision> swaps;
    if (capacity_ <= 0 || max_swaps <= 0) return swaps;

    std::vector<std::pair<double, ExpertId>> cold_res, hot_out;
    cold_res.reserve(resident_count_);
    hot_out.reserve(2048);

    // Per-slot upgrade: swap the coldest resident expert of each layer with the
    // hottest non-resident candidate of the SAME layer. This works when the cache
    // is completely full and keeps the per-layer quota distribution intact.
    int res_in_slot[kTotalExpertSlots] = {};
    for (int s = 0; s < kTotalExpertSlots; ++s) {
        for (int e = 0; e < kNumExperts; ++e) {
            if (resident_[s][e]) res_in_slot[s]++;
        }
    }

    std::vector<std::pair<double, SwapDecision>> ranked;
    for (int s = 0; s < kTotalExpertSlots; ++s) {
        int q = quota_[s];
        if (q <= 0) continue;
        std::vector<std::pair<double, int>> res, out;
        int extra_room = q - res_in_slot[s];
        for (int e = 0; e < kNumExperts; ++e) {
            double sc = compute_score(s, e);
            if (resident_[s][e]) {
                res.push_back({sc, e});
            } else if (count_[s][e] >= 2 && sc > 0.0) {
                out.push_back({sc, e});
            }
        }
        // Only residents in slots above quota are strongly evictable; at quota the
        // coldest resident can still be upgraded by a clearly hotter candidate.
        std::sort(res.begin(), res.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        size_t n = std::min(res.size(), out.size() + static_cast<size_t>(std::max(0, extra_room)));
        size_t ri = 0;
        for (size_t oi = 0; oi < out.size(); ++oi) {
            // Pair the hottest candidate with the coldest resident of this layer.
            if (ri >= res.size()) break;
            double gain = out[oi].first - res[ri].first;
            if (gain <= min_gain) break;
            SwapDecision sd;
            sd.evict = ExpertId{static_cast<uint16_t>(s), static_cast<uint16_t>(res[ri].second)};
            sd.load = ExpertId{static_cast<uint16_t>(s), static_cast<uint16_t>(out[oi].second)};
            sd.score_gain = static_cast<float>(gain);
            ranked.push_back({gain, sd});
            ri++;
            if (ranked.size() >= static_cast<size_t>(max_swaps) * 4) break;
        }
        (void)n;
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < ranked.size() && swaps.size() < static_cast<size_t>(max_swaps); ++i) {
        swaps.push_back(ranked[i].second);
    }
    return swaps;
}

std::vector<SwapDecision> ResidencyController::compute_decode_swaps(int max_swaps) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<SwapDecision> swaps;
    std::vector<std::pair<uint32_t, SwapDecision>> ranked;
    if (capacity_ > 0 && max_swaps > 0) {
        // Candidate must be clearly recurring in the window (at least ~10% of steps).
        const uint32_t min_recent = std::max<uint32_t>(3, static_cast<uint32_t>(rebalance_interval_ / 8));
        for (int s = 0; s < kTotalExpertSlots; ++s) {
            if (quota_[s] <= 0) continue;
            std::vector<std::pair<uint32_t, int>> res, out;
            for (int e = 0; e < kNumExperts; ++e) {
                uint32_t rc = recent_[s][e];
                if (resident_[s][e]) {
                    res.push_back({rc, e});
                    // Prefer evicting residents that were unused this window.
                } else if (rc >= min_recent) {
                    out.push_back({rc, e});
                }
            }
            // Eviction order: lowest recent count first; tie-break by lowest EWMA score.
            std::sort(res.begin(), res.end(), [&](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first < b.first;
                return compute_score(s, a.second) < compute_score(s, b.second);
            });
            // Candidate order: hottest recent count first; tie-break by EWMA score.
            std::sort(out.begin(), out.end(), [&](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return compute_score(s, a.second) > compute_score(s, b.second);
            });
            size_t ri = 0;
            for (const auto& o : out) {
                if (ri >= res.size()) break;
                const auto& v = res[ri];
                // Only replace a resident that was colder in the recent window.
                if (v.first >= o.first) break;
                if (v.first > 0 && o.first < v.first * 2) break;
                SwapDecision sd;
                sd.evict = ExpertId{static_cast<uint16_t>(s), static_cast<uint16_t>(v.second)};
                sd.load = ExpertId{static_cast<uint16_t>(s), static_cast<uint16_t>(o.second)};
                sd.score_gain = static_cast<float>(o.first - v.first);
                ranked.push_back({o.first - v.first, sd});
                ri++;
            }
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < ranked.size() && swaps.size() < static_cast<size_t>(max_swaps); ++i) {
            swaps.push_back(ranked[i].second);
        }
    }
    for (int s = 0; s < kTotalExpertSlots; ++s) recent_[s].fill(0);
    return swaps;
}

std::vector<SwapDecision> ResidencyController::compute_promotions(const std::vector<ExpertId>& wanted, int max_swaps) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<SwapDecision> swaps;
    if (capacity_ <= 0 || max_swaps <= 0) return swaps;

    std::array<std::vector<std::pair<double, int>>, kTotalExpertSlots> cold_res;
    std::array<size_t, kTotalExpertSlots> ptr{};
    std::array<uint8_t, kTotalExpertSlots> built{};
    std::vector<ExpertId> loaded;

    for (const auto& w : wanted) {
        if (swaps.size() >= static_cast<size_t>(max_swaps)) break;
        if (w.slot >= kTotalExpertSlots || w.exp >= kNumExperts) continue;
        if (resident_[w.slot][w.exp]) continue;
        bool dup = false;
        for (const auto& le : loaded) {
            if (le == w) { dup = true; break; }
        }
        if (dup) continue;
        int s = w.slot;
        if (!built[s]) {
            built[s] = 1;
            for (int e = 0; e < kNumExperts; ++e) {
                if (resident_[s][e]) cold_res[s].push_back({compute_score(s, e), e});
            }
            std::sort(cold_res[s].begin(), cold_res[s].end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        if (ptr[s] >= cold_res[s].size()) continue; // no victim available in this layer
        int victim = cold_res[s][ptr[s]++].second;
        SwapDecision sd;
        sd.evict = ExpertId{static_cast<uint16_t>(s), static_cast<uint16_t>(victim)};
        sd.load = w;
        sd.score_gain = 0.0f;
        swaps.push_back(sd);
        loaded.push_back(w);
    }
    return swaps;
}

bool ResidencyController::save_profile(const std::string& path, std::string* err) const {
    JsonValue root = to_profile_json(256);
    std::string data = json_dump(root);
    // Create the parent directory if it does not exist yet (no shell involved).
    size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        std::error_code ec;
        std::filesystem::create_directories(path.substr(0, slash), ec);
    }
    // Write to a temp file and rename so a crash never leaves a partial profile.
    std::string tmp_path = path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "w");
    if (!f) {
        if (err) *err = "failed to write profile " + path;
        return false;
    }
    bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::remove(tmp_path.c_str());
        if (err) *err = "failed to write profile " + path;
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        if (err) *err = "failed to replace profile " + path;
        return false;
    }
    return true;
}

bool ResidencyController::load_profile(const std::string& path, std::string* err) {
    std::string raw;
    if (!SafetensorsIndex::read_entire_file(path, raw)) {
        if (err) *err = "profile not found: " + path;
        return false;
    }
    JsonValue root;
    if (!json_parse(raw, root, err)) return false;

    std::lock_guard<std::mutex> lk(mu_);
    step_ = static_cast<uint64_t>(root.at("total_steps").get_int(0));
    // Clear old tables so a reload never keeps stale experts from a previous profile.
    for (int s = 0; s < kTotalExpertSlots; ++s) {
        count_[s].fill(0);
        ewma_[s].fill(0.0f);
        last_step_[s].fill(0);
        recent_[s].fill(0);
    }
    const auto& layers = root.at("layers");
    if (layers.is_arr()) {
        for (size_t s = 0; s < layers.arr_val.size() && s < kTotalExpertSlots; ++s) {
            const auto& arr = layers.arr_val[s];
            if (!arr.is_arr()) continue;
            for (const auto& item : arr.arr_val) {
                int e = static_cast<int>(item.at("e").get_int(-1));
                if (e < 0 || e >= kNumExperts) continue;
                count_[s][e] = static_cast<uint64_t>(item.at("c").get_int(0));
                ewma_[s][e] = static_cast<float>(item.at("w").get_num(0.0));
                last_step_[s][e] = static_cast<uint64_t>(item.at("t").get_int(0));
            }
        }
    }
    return true;
}

ResidencyTelemetry ResidencyController::telemetry() const {
    ResidencyTelemetry t;
    std::lock_guard<std::mutex> lk(mu_);
    t.total_steps = step_;
    t.total_activations = total_activations_.load(std::memory_order_relaxed);
    t.cache_hits = cache_hits_.load(std::memory_order_relaxed);
    t.cache_misses = cache_misses_.load(std::memory_order_relaxed);
    uint64_t tot = t.cache_hits + t.cache_misses;
    t.hit_rate_pct = tot > 0 ? (100.0 * static_cast<double>(t.cache_hits) / static_cast<double>(tot)) : 0.0;
    t.evictions = evictions_.load(std::memory_order_relaxed);
    t.prefetches_issued = prefetches_issued_.load(std::memory_order_relaxed);
    t.prefetches_hit = prefetches_hit_.load(std::memory_order_relaxed);
    t.pcie_stall_ms_total = pcie_stall_ms_total_;
    t.pcie_stall_ms_recent = pcie_stall_ms_recent_;
    t.avg_h2d_us = h2d_count_ > 0 ? (h2d_us_sum_ / static_cast<double>(h2d_count_)) : 0.0;
    t.resident_count = resident_count_;
    t.cache_capacity = capacity_;
    return t;
}

JsonValue ResidencyController::to_profile_json(int top_n_per_layer) const {
    std::lock_guard<std::mutex> lk(mu_);
    JsonValue root = JsonValue::make_obj();
    root["version"] = JsonValue::make_num(1);
    root["model"] = JsonValue::make_str("agnes-3.1-flash");
    root["total_steps"] = JsonValue::make_num(static_cast<double>(step_));
    root["total_activations"] = JsonValue::make_num(static_cast<double>(total_activations_.load()));
    JsonValue layers = JsonValue::make_arr();
    for (int s = 0; s < kTotalExpertSlots; ++s) {
        std::vector<std::pair<float, int>> items;
        for (int e = 0; e < kNumExperts; ++e) {
            if (count_[s][e] > 0 || ewma_[s][e] > 0.0f) {
                items.emplace_back(ewma_[s][e], e);
            }
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        JsonValue arr = JsonValue::make_arr();
        for (size_t i = 0; i < items.size() && static_cast<int>(i) < top_n_per_layer; ++i) {
            int e = items[i].second;
            JsonValue obj = JsonValue::make_obj();
            obj["e"] = JsonValue::make_num(e);
            obj["c"] = JsonValue::make_num(static_cast<double>(count_[s][e]));
            obj["w"] = JsonValue::make_num(ewma_[s][e]);
            obj["t"] = JsonValue::make_num(static_cast<double>(last_step_[s][e]));
            obj["r"] = JsonValue::make_bool(resident_[s][e] != 0);
            arr.arr_val.push_back(std::move(obj));
        }
        layers.arr_val.push_back(std::move(arr));
    }
    root["layers"] = std::move(layers);
    return root;
}

JsonValue ResidencyController::top_experts_heatmap(int top_n) const {
    std::lock_guard<std::mutex> lk(mu_);
    JsonValue arr = JsonValue::make_arr();
    for (int s = 0; s < kNumPhysicalLayers; ++s) {
        std::vector<std::pair<float, int>> items;
        items.reserve(kNumExperts);
        int res_in_layer = 0;
        for (int e = 0; e < kNumExperts; ++e) {
            if (resident_[s][e]) res_in_layer++;
            if (ewma_[s][e] > 0.0f || count_[s][e] > 0) {
                items.emplace_back(ewma_[s][e], e);
            }
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        JsonValue row = JsonValue::make_obj();
        row["slot"] = JsonValue::make_num(s);
        row["shared"] = JsonValue::make_bool(s >= kSharedBlockStart && s < kSharedBlockStart + kSharedBlockPeriod);
        row["resident"] = JsonValue::make_num(res_in_layer);
        JsonValue top = JsonValue::make_arr();
        for (size_t i = 0; i < items.size() && static_cast<int>(i) < top_n; ++i) {
            int e = items[i].second;
            JsonValue obj = JsonValue::make_obj();
            obj["e"] = JsonValue::make_num(e);
            obj["w"] = JsonValue::make_num(items[i].first);
            obj["r"] = JsonValue::make_bool(resident_[s][e] != 0);
            top.arr_val.push_back(std::move(obj));
        }
        row["top"] = std::move(top);
        arr.arr_val.push_back(std::move(row));
    }
    return arr;
}

} // namespace agnes
