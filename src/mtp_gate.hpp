#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>

namespace agnes {

enum class MtpMode { Auto, On, Off };

struct MtpTelemetry {
    std::string mode;
    bool active = false;
    int draft_len = 0;
    double acceptance_rate_pct = 0.0;
    uint64_t drafted_tokens = 0;
    uint64_t accepted_tokens = 0;
};

// Adaptive speculative decoding / MTP gating controller.
// Automatically enables and scales draft length (0..3) when acceptance rate is high,
// and backs off to 0 when acceptance drops so zero compute is wasted.
class MtpGateController {
public:
    void set_mode(MtpMode m) { mode_.store(static_cast<int>(m), std::memory_order_relaxed); }
    MtpMode mode() const { return static_cast<MtpMode>(mode_.load(std::memory_order_relaxed)); }

    // The engine verifies one draft token per step. max_draft_len=0 disables
    // drafting; any value >= 1 allows one draft token.
    void set_max_draft_len(int k) { max_draft_.store(k > 0 ? 1 : 0, std::memory_order_relaxed); }
    int max_draft_len() const { return max_draft_.load(std::memory_order_relaxed); }

    int recommended_draft_len() const {
        MtpMode m = mode();
        if (m == MtpMode::Off) return 0;
        if (max_draft_.load(std::memory_order_relaxed) <= 0) return 0;
        if (m == MtpMode::On) return 1;
        return current_k_.load(std::memory_order_relaxed) > 0 ? 1 : 0;
    }

    // Called once per decode step by the engine. In Auto mode, after backing off to 0,
    // it re-probes with a single draft every kProbeEvery steps so the gate can recover.
    int next_draft_len() {
        MtpMode m = mode();
        if (m == MtpMode::Off) return 0;
        if (max_draft_.load(std::memory_order_relaxed) <= 0) return 0;
        if (m == MtpMode::On) return recommended_draft_len();
        int k = current_k_.load(std::memory_order_relaxed);
        if (k > 0) return k;
        uint64_t c = probe_steps_.fetch_add(1, std::memory_order_relaxed);
        return (c % kProbeEvery) == 0 ? 1 : 0;
    }

    void record_verification(int drafted, int accepted) {
        if (drafted <= 0) return;
        drafted_.fetch_add(static_cast<uint64_t>(drafted), std::memory_order_relaxed);
        accepted_.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);

        double ratio = static_cast<double>(accepted) / static_cast<double>(drafted);
        double prev = ewma_acc_.load(std::memory_order_relaxed);
        double next = 0.80 * prev + 0.20 * ratio;
        ewma_acc_.store(next, std::memory_order_relaxed);

        int k = (next >= 0.30) ? 1 : 0;
        current_k_.store(k, std::memory_order_relaxed);
    }

    MtpTelemetry telemetry(bool model_has_mtp) const {
        MtpTelemetry t;
        MtpMode m = mode();
        t.mode = (m == MtpMode::Auto) ? "auto" : (m == MtpMode::On ? "on" : "off");
        t.draft_len = model_has_mtp ? recommended_draft_len() : 0;
        t.active = model_has_mtp && t.draft_len > 0;
        t.acceptance_rate_pct = ewma_acc_.load(std::memory_order_relaxed) * 100.0;
        t.drafted_tokens = drafted_.load(std::memory_order_relaxed);
        t.accepted_tokens = accepted_.load(std::memory_order_relaxed);
        return t;
    }

private:
    static constexpr uint64_t kProbeEvery = 32;
    std::atomic<int> mode_{static_cast<int>(MtpMode::Auto)};
    std::atomic<int> max_draft_{1};
    std::atomic<int> current_k_{1};
    std::atomic<double> ewma_acc_{0.50};
    std::atomic<uint64_t> drafted_{0};
    std::atomic<uint64_t> accepted_{0};
    std::atomic<uint64_t> probe_steps_{0};
};

} // namespace agnes
