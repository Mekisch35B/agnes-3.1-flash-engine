#pragma once

#include "common.hpp"
#include "pack_format.hpp"
#include "quant.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace agnes {

struct NgramTelemetry {
    uint64_t lookups = 0;
    uint64_t ram_hits = 0;
    uint64_t ssd_reads = 0;
    uint64_t ssd_bytes_read = 0;
    uint64_t cache_used_bytes = 0;
    uint64_t cache_cap_bytes = 0;
    double avg_ssd_read_us = 0.0;
};

// Direct-mapped / 4-way set-associative hot row cache backed by SSD pread on ngram.bin.
// Zero host RAM thrashing: strictly bounded by cache_mb (default 512 MiB).
class NgramStore {
public:
    ~NgramStore();

    bool open(const std::string& ngram_bin_path, size_t cache_mb = 512, std::string* err = nullptr);
    void close();

    // Lookup the 16 n-gram rows (8 bigram + 8 trigram) for a token given the previous 2 token IDs
    // (respecting EOS segment boundaries matching AgnesMoeTextNGramEmbedding).
    // Writes kPleEmbedDim (2048) floats to dst.
    void lookup_token(int prev2_id, int prev1_id, int curr_id, float* dst);

    // Exact hash computation matching AgnesMoeTextNGramEmbedding
    void compute_ngram_ids(int prev2_id, int prev1_id, int curr_id, int64_t out_ids[kNgramNumHeads]) const;

    NgramTelemetry telemetry() const;
    int eos_token_id() const { return kTokEndOfText; }
    bool is_open() const { return fd_ >= 0; }

private:
    struct CacheSlot {
        uint64_t key = UINT64_MAX;
        uint32_t stamp = 0;
        RowQ8_NG row{};
    };

    int fd_ = -1;
    NgramBlobHeader hdr_{};
    static constexpr size_t kWays = 4;
    size_t num_sets_ = 0;
    std::vector<CacheSlot> cache_;
    uint32_t clock_ = 1;
    std::mutex mu_;

    std::atomic<uint64_t> lookups_{0};
    std::atomic<uint64_t> ram_hits_{0};
    std::atomic<uint64_t> ssd_reads_{0};
    std::atomic<uint64_t> ssd_bytes_{0};
    std::atomic<uint64_t> ssd_time_us_{0};
    std::atomic<uint64_t> cache_used_entries_{0};

    // Parallel row-lookup pool: the 16 n-gram rows are fetched from SSD concurrently
    // instead of 16 sequential preads (16x lower latency on cache misses).
    static constexpr int kLookupThreads = 16;
    std::vector<std::thread> workers_;
    std::mutex job_mu_;
    std::condition_variable job_cv_;
    bool stop_workers_ = false;
    uint64_t job_gen_ = 0;
    std::array<uint64_t, 16> job_ids_{};
    std::array<RowQ8_NG, 16> job_rows_{};
    std::atomic<int> job_remaining_{0};
    std::mutex done_mu_;
    std::condition_variable done_cv_;

    void worker_loop(int tid);
    void fetch_row(uint64_t row_id, RowQ8_NG& out);
};

} // namespace agnes
