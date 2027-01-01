#include "ngram_store.hpp"

#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace agnes {

NgramStore::~NgramStore() {
    close();
}

void NgramStore::close() {
    {
        std::lock_guard<std::mutex> lk(job_mu_);
        stop_workers_ = true;
    }
    job_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
    stop_workers_ = false;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    cache_.clear();
    num_sets_ = 0;
    cache_used_entries_.store(0, std::memory_order_relaxed);
}

bool NgramStore::open(const std::string& ngram_bin_path, size_t cache_mb, std::string* err) {
    close();
    fd_ = ::open(ngram_bin_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (err) *err = "failed to open " + ngram_bin_path;
        return false;
    }
    ssize_t r = ::pread(fd_, &hdr_, sizeof(hdr_), 0);
    if (r != static_cast<ssize_t>(sizeof(hdr_)) || hdr_.magic != kPackMagicNgram ||
        hdr_.row_bytes != sizeof(RowQ8_NG)) {
        close();
        if (err) *err = "invalid or old-format ngram.bin header: " + ngram_bin_path;
        return false;
    }

    // Hint random access so Linux page cache doesn't waste RAM doing aggressive readahead
    ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);

    size_t target_bytes = cache_mb * 1024ULL * 1024ULL;
    size_t set_bytes = kWays * sizeof(CacheSlot);
    size_t sets = target_bytes / set_bytes;
    if (sets < 1024) sets = 1024;
    // Round down to power of two for fast bitmasking
    size_t pow2 = 1;
    while (pow2 * 2 <= sets) pow2 *= 2;
    num_sets_ = pow2;
    cache_.assign(num_sets_ * kWays, CacheSlot{});
    cache_used_entries_.store(0, std::memory_order_relaxed);
    clock_ = 1;
    workers_.reserve(kLookupThreads);
    for (int i = 0; i < kLookupThreads; ++i) {
        workers_.emplace_back([this, i] { worker_loop(i); });
    }
    return true;
}

void NgramStore::compute_ngram_ids(int prev2_id, int prev1_id, int curr_id, int64_t out_ids[kNgramNumHeads]) const {
    // Match AgnesMoeTextNGramEmbedding::_shift_right_ignore_eos
    // If curr_id == eos, all shifted positions stay valid except earlier ones stop at eos.
    const int64_t eos = kTokEndOfText;
    int64_t s0 = curr_id;
    // Shifted history stops at the most recent EOS, including when the current token is EOS.
    int64_t s1 = (prev1_id == eos) ? eos : prev1_id;
    int64_t s2 = (prev1_id == eos || prev2_id == eos) ? eos : prev2_id;

    uint64_t m0 = static_cast<uint64_t>(hdr_.layer_multipliers[0]);
    uint64_t m1 = static_cast<uint64_t>(hdr_.layer_multipliers[1]);
    uint64_t m2 = static_cast<uint64_t>(hdr_.layer_multipliers[2]);

    // Python signed int64 multiplication + bitwise XOR wrapped in 64-bit two's complement
    uint64_t term0 = static_cast<uint64_t>(s0) * m0;
    uint64_t term1 = static_cast<uint64_t>(s1) * m1;
    uint64_t term2 = static_cast<uint64_t>(s2) * m2;

    int64_t mix2 = static_cast<int64_t>(term0 ^ term1);
    int64_t mix3 = static_cast<int64_t>(term0 ^ term1 ^ term2);

    // PyTorch torch.remainder for signed int64 matches Python floor modulo (always non-negative for positive divisor)
    auto py_mod = [](int64_t a, int64_t b) -> int64_t {
        int64_t r = a % b;
        return r < 0 ? r + b : r;
    };

    for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
        int64_t vsz = hdr_.head_vocab_sizes[h];
        out_ids[h] = (vsz > 0) ? (hdr_.head_offsets[h] + py_mod(mix2, vsz)) : 0;
    }
    for (int h = kNgramHeadsPerOrder; h < kNgramNumHeads; ++h) {
        int64_t vsz = hdr_.head_vocab_sizes[h];
        out_ids[h] = (vsz > 0) ? (hdr_.head_offsets[h] + py_mod(mix3, vsz)) : 0;
    }
}

void NgramStore::fetch_row(uint64_t row_id, RowQ8_NG& out) {
    lookups_.fetch_add(1, std::memory_order_relaxed);
    if (row_id >= hdr_.total_rows) {
        std::memset(&out, 0, sizeof(out));
        return;
    }

    // Splitmix hash for set index
    uint64_t h = row_id * 0x9E3779B97F4A7C15ULL;
    size_t set_idx = (h >> 32) & (num_sets_ - 1);
    CacheSlot* base = &cache_[set_idx * kWays];

    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t w = 0; w < kWays; ++w) {
            if (base[w].key == row_id) {
                base[w].stamp = ++clock_;
                out = base[w].row;
                ram_hits_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }

    // SSD miss -> pread 130 bytes (outside lock so parallel lookups overlap)
    uint64_t off = hdr_.data_offset + row_id * sizeof(RowQ8_NG);
    uint64_t t0 = now_us();
    RowQ8_NG fetched{};
    ssize_t r = ::pread(fd_, &fetched, sizeof(RowQ8_NG), static_cast<off_t>(off));
    uint64_t dt = now_us() - t0;
    ssd_reads_.fetch_add(1, std::memory_order_relaxed);
    ssd_bytes_.fetch_add(sizeof(RowQ8_NG), std::memory_order_relaxed);
    ssd_time_us_.fetch_add(dt, std::memory_order_relaxed);
    if (r != static_cast<ssize_t>(sizeof(RowQ8_NG))) {
        std::memset(&fetched, 0, sizeof(fetched));
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        size_t victim = 0;
        uint32_t oldest = UINT32_MAX;
        for (size_t w = 0; w < kWays; ++w) {
            if (base[w].key == UINT64_MAX) { victim = w; break; }
            if (base[w].stamp < oldest) { oldest = base[w].stamp; victim = w; }
        }
        bool was_empty = (base[victim].key == UINT64_MAX);
        base[victim].key = row_id;
        base[victim].stamp = ++clock_;
        base[victim].row = fetched;
        if (was_empty) cache_used_entries_.fetch_add(1, std::memory_order_relaxed);
    }
    out = fetched;
}

void NgramStore::worker_loop(int tid) {
    uint64_t seen = 0;
    for (;;) {
        uint64_t row_id = 0;
        {
            std::unique_lock<std::mutex> lk(job_mu_);
            job_cv_.wait(lk, [&] { return stop_workers_ || job_gen_ != seen; });
            if (stop_workers_) return;
            seen = job_gen_;
            row_id = job_ids_[tid];
        }
        RowQ8_NG row;
        fetch_row(row_id, row);
        job_rows_[tid] = row;
        if (job_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(done_mu_);
            done_cv_.notify_one();
        }
    }
}

void NgramStore::lookup_token(int prev2_id, int prev1_id, int curr_id, float* dst) {
    if (fd_ < 0 || workers_.empty()) {
        if (fd_ < 0) {
            std::memset(dst, 0, sizeof(float) * kPleEmbedDim);
            return;
        }
    }
    int64_t ids[kNgramNumHeads];
    compute_ngram_ids(prev2_id, prev1_id, curr_id, ids);
    if (workers_.size() == kLookupThreads) {
        job_remaining_.store(kLookupThreads, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(job_mu_);
            for (int h = 0; h < kLookupThreads; ++h) job_ids_[h] = static_cast<uint64_t>(ids[h]);
            job_gen_++;
        }
        job_cv_.notify_all();
        {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] { return job_remaining_.load(std::memory_order_acquire) == 0; });
        }
        for (int h = 0; h < kNgramNumHeads; ++h) {
            dequantize_row_q8_ng(job_rows_[h], dst + h * kNgramHeadDim);
        }
        return;
    }
    RowQ8_NG row;
    for (int h = 0; h < kNgramNumHeads; ++h) {
        fetch_row(static_cast<uint64_t>(ids[h]), row);
        dequantize_row_q8_ng(row, dst + h * kNgramHeadDim);
    }
}

NgramTelemetry NgramStore::telemetry() const {
    NgramTelemetry t;
    t.lookups = lookups_.load(std::memory_order_relaxed);
    t.ram_hits = ram_hits_.load(std::memory_order_relaxed);
    t.ssd_reads = ssd_reads_.load(std::memory_order_relaxed);
    t.ssd_bytes_read = ssd_bytes_.load(std::memory_order_relaxed);
    t.cache_cap_bytes = num_sets_ * kWays * sizeof(CacheSlot);
    t.cache_used_bytes = std::min(t.cache_cap_bytes,
                                   cache_used_entries_.load(std::memory_order_relaxed) * sizeof(CacheSlot));
    uint64_t us = ssd_time_us_.load(std::memory_order_relaxed);
    t.avg_ssd_read_us = t.ssd_reads > 0 ? static_cast<double>(us) / static_cast<double>(t.ssd_reads) : 0.0;
    return t;
}

} // namespace agnes
