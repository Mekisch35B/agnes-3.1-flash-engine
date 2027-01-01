#pragma once

#include "common.hpp"
#include "json.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace agnes {

struct ExpertId {
    uint16_t slot = 0; // 0..40 (40 = MTP)
    uint16_t exp = 0;  // 0..255
    bool operator==(const ExpertId& o) const { return slot == o.slot && exp == o.exp; }
};

struct SwapDecision {
    ExpertId evict;
    ExpertId load;
    float score_gain = 0.0f;
};

struct ResidencyTelemetry {
    uint64_t total_steps = 0;
    uint64_t total_activations = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    double hit_rate_pct = 0.0;
    uint64_t evictions = 0;
    uint64_t prefetches_issued = 0;
    uint64_t prefetches_hit = 0;
    double pcie_stall_ms_total = 0.0;
    double pcie_stall_ms_recent = 0.0;
    double avg_h2d_us = 0.0;
    int resident_count = 0;
    int cache_capacity = 0;
};

// Live Expert Frequency & Co-Activation Tracker + Self-Tuning Residency Controller.
// Tracks all 41 physical expert slots x 256 experts (10,496 total experts).
// Note: Logical layers 16-27 automatically map into physical slots 16-19 -> 3x cache leverage!
class ResidencyController {
public:
    ResidencyController();

    void set_capacity(int max_vram_experts);
    void set_ewma_alpha(float alpha) { ewma_alpha_ = alpha; }
    void set_rebalance_interval(uint64_t interval) { rebalance_interval_ = interval; }

    // Called on every layer decode step with the top-k routed experts.
    // Records activation counts, EWMA frequencies, recency, co-activation transitions
    // from prev_slot -> slot, and cache hit/miss stats.
    void record_activations(
        int slot,
        const int* prev_topk,
        int prev_k,
        const int* topk,
        int k,
        const uint8_t* was_resident,
        bool is_prefetch_hit_mask_available = false,
        const uint8_t* was_prefetched = nullptr,
        int prev_slot = -1,
        bool count_recent = true);

    void record_h2d_transfer(int slot, int exp, double h2d_us, bool stalled);
    void record_prefetch_issued(int count);
    void record_eviction(int count);
    void advance_step();

    // Update resident state mirror
    void mark_resident(int slot, int exp, bool resident);
    bool is_resident(int slot, int exp) const;

    // Predict top-P likely-needed experts for next_slot given curr_slot's selected experts.
    // Only returns experts NOT currently resident in VRAM.
    std::vector<int> predict_prefetch(int curr_slot, const int* curr_topk, int k, int next_slot, int max_prefetch = 3) const;

    // Initial warm-start ranking (highest composite score from loaded profile)
    std::vector<ExpertId> rank_for_warmstart(int limit) const;

    // Periodic self-tuning eviction/pinning recommendations (protects hot experts, swaps in rising ones).
    // Returns up to max_swaps beneficial swaps when score_gain > min_gain.
    std::vector<SwapDecision> compute_rebalance_swaps(int max_swaps = 32, float min_gain = 0.02f) const;

    // Decode-window swap policy: promotes experts that were repeatedly routed in the
    // last decode window (recent_ counts) and evicts residents unused in that window.
    // Clears recent_ counts. Designed for topic shifts without steady-state churn.
    std::vector<SwapDecision> compute_decode_swaps(int max_swaps = 16);

    // Promote a list of wanted experts (in priority order, e.g. previous token's routing)
    // into the VRAM cache by evicting the coldest resident of the same layer.
    std::vector<SwapDecision> compute_promotions(const std::vector<ExpertId>& wanted, int max_swaps) const;

    bool should_rebalance() const {
        return rebalance_interval_ > 0 && (step_ % rebalance_interval_) == 0 && step_ > 0;
    }

    // Persistence
    bool save_profile(const std::string& path, std::string* err = nullptr) const;
    bool load_profile(const std::string& path, std::string* err = nullptr);
    void reset_profile();

    // Telemetry snapshot & JSON for WebUI heatmap
    ResidencyTelemetry telemetry() const;
    JsonValue to_profile_json(int top_n_per_layer = 8) const;
    JsonValue top_experts_heatmap(int top_n = 8) const;

    double compute_score(int slot, int exp) const;

private:
    static constexpr int kCoactEntries = 8; // compact top-8 outgoing transitions per (slot, prev_exp)

    struct CoactEdge {
        uint8_t next_exp = 0;
        uint8_t next_slot = 0; // physical slot the edge leads to (breaks 19->16 vs 19->20 ambiguity)
        uint16_t count = 0;
    };

    mutable std::mutex mu_;
    int capacity_ = 0;
    int resident_count_ = 0;
    // Weighted per-slot VRAM quota (shared block slots 16..19 get 3x because they run 3 passes).
    std::array<int, kTotalExpertSlots> quota_{};
    float ewma_alpha_ = 0.02f;
    float decay_factor_ = 0.9985f;
    uint64_t rebalance_interval_ = 64;
    uint64_t step_ = 0;

    // Per (slot, expert) tables (41 x 256 = 10,496 entries -> tiny < 250 KB!)
    std::array<std::array<uint64_t, kNumExperts>, kTotalExpertSlots> count_{};
    std::array<std::array<float, kNumExperts>, kTotalExpertSlots> ewma_{};
    std::array<std::array<uint64_t, kNumExperts>, kTotalExpertSlots> last_step_{};
    std::array<std::array<float, kNumExperts>, kTotalExpertSlots> h2d_us_ewma_{};
    std::array<std::array<uint8_t, kNumExperts>, kTotalExpertSlots> resident_{};
    // Activations seen in the current decode window (reset at each decode rebalance).
    std::array<std::array<uint32_t, kNumExperts>, kTotalExpertSlots> recent_{};

    // Compact co-activation tracker: coact_[prev_slot][prev_exp][0..7] -> next_exp in (prev_slot+1)
    // 41 * 256 * 8 * 4 bytes = ~335 KB total!
    std::array<std::array<std::array<CoactEdge, kCoactEntries>, kNumExperts>, kTotalExpertSlots> coact_{};

    std::atomic<uint64_t> total_activations_{0};
    std::atomic<uint64_t> cache_hits_{0};
    std::atomic<uint64_t> cache_misses_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> prefetches_issued_{0};
    std::atomic<uint64_t> prefetches_hit_{0};
    uint64_t h2d_count_ = 0;
    double h2d_us_sum_ = 0.0;
    double pcie_stall_ms_total_ = 0.0;
    double pcie_stall_ms_recent_ = 0.0;
};

} // namespace agnes
