#include "expert_reader.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace agnes {

namespace {

constexpr uint64_t kAlign = 4096;
inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

} // namespace

ExpertReader::~ExpertReader() { close(); }

bool ExpertReader::open(const std::string& path, uint64_t data_offset, uint64_t total_experts,
                        uint64_t stride, int num_threads, int num_buffers, std::string* err) {
    close();
    if (stride == 0 || total_experts == 0) {
        if (err) *err = "invalid expert geometry";
        return false;
    }
    num_threads_ = std::max(1, num_threads);
    num_buffers_ = std::max(num_threads_, num_buffers);

    int ofd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    bool direct = ofd >= 0;
    if (ofd < 0) ofd = ::open(path.c_str(), O_RDONLY);
    if (ofd < 0) {
        if (err) *err = std::string("failed to open ") + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (::fstat(ofd, &st) != 0) {
        if (err) *err = std::string("fstat failed: ") + std::strerror(errno);
        ::close(ofd);
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);

    // If direct I/O opened, check that an aligned probe read works.
    if (direct) {
        uint64_t aligned_off = data_offset - (data_offset % kAlign);
        bool probe_ok = false;
        if (file_size_ >= aligned_off + kAlign) {
            void* p = nullptr;
            if (posix_memalign(&p, kAlign, kAlign) == 0) {
                ssize_t r = ::pread(ofd, p, kAlign, static_cast<off_t>(aligned_off));
                probe_ok = (r == static_cast<ssize_t>(kAlign));
                std::free(p);
            }
        }
        if (!probe_ok) {
            ::close(ofd);
            ofd = ::open(path.c_str(), O_RDONLY);
            direct = false;
            if (ofd < 0) {
                if (err) *err = std::string("failed to open ") + path + ": " + std::strerror(errno);
                return false;
            }
        }
    }
    fd_ = ofd;
    direct_io_ = direct;
    data_offset_ = data_offset;
    total_experts_ = total_experts;
    stride_ = stride;

    // Buffer holds up to one alignment prefix plus the stride, rounded up.
    const uint64_t buf_bytes = align_up(stride_ + kAlign, kAlign);
    slots_.clear();
    slots_.reserve(static_cast<size_t>(num_buffers_));
    for (int i = 0; i < num_buffers_; ++i) slots_.emplace_back();
    bufs_.assign(static_cast<size_t>(num_buffers_), nullptr);
    for (int i = 0; i < num_buffers_; ++i) {
        void* p = nullptr;
        if (posix_memalign(&p, kAlign, static_cast<size_t>(buf_bytes)) != 0) {
            if (err) *err = "out of memory for expert read buffers";
            close();
            return false;
        }
        bufs_[static_cast<size_t>(i)] = static_cast<uint8_t*>(p);
        slots_[static_cast<size_t>(i)].buf = static_cast<uint8_t*>(p);
        slots_[static_cast<size_t>(i)].expert = 0;
        slots_[static_cast<size_t>(i)].state = 0;
    }

    stop_ = false;
    queue_.clear();
    workers_.reserve(static_cast<size_t>(num_threads_));
    for (int i = 0; i < num_threads_; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    }
    return true;
}

void ExpertReader::close() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }
    for (uint8_t* b : bufs_) std::free(b);
    bufs_.clear();
    slots_.clear();
    queue_.clear();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    direct_io_ = false;
    stop_ = false;
}

void ExpertReader::worker_loop() {
    for (;;) {
        int id = -1;
        uint64_t expert = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) return;
            id = queue_.front();
            queue_.pop_front();
            slots_[static_cast<size_t>(id)].state = 2;
            expert = slots_[static_cast<size_t>(id)].expert;
        }
        Slot& sl = slots_[static_cast<size_t>(id)];

        const uint64_t off = data_offset_ + expert * stride_;
        const uint64_t aligned_off = off - (off % kAlign);
        const uint64_t prefix = off - aligned_off;
        const uint64_t need = prefix + stride_;
        const uint64_t len = align_up(need, kAlign);

        uint64_t done_b = 0;
        bool ok = (aligned_off + need <= file_size_);
        while (ok && done_b < len) {
            ssize_t r = ::pread(fd_, sl.buf + done_b, static_cast<size_t>(len - done_b),
                                static_cast<off_t>(aligned_off + done_b));
            if (r < 0) {
                if (errno == EINTR) continue;
                ok = false;
                break;
            }
            if (r == 0) break; // EOF: enough if done_b >= need (checked below)
            done_b += static_cast<uint64_t>(r);
        }
        ok = ok && done_b >= need;
        {
            std::lock_guard<std::mutex> lk(mu_);
            sl.state = ok ? 3 : 4;
        }
        done_cv_.notify_all();
    }
}

int ExpertReader::request(uint64_t expert_index) {
    if (fd_ < 0 || expert_index >= total_experts_) return -1;
    std::lock_guard<std::mutex> lk(mu_);
    for (int i = 0; i < num_buffers_; ++i) {
        Slot& sl = slots_[static_cast<size_t>(i)];
        if (sl.state == 0) {
            sl.state = 1;
            sl.expert = expert_index;
            queue_.push_back(i);
            cv_.notify_one();
            return i;
        }
    }
    return -1;
}

int ExpertReader::status(int id) {
    if (id < 0 || id >= num_buffers_) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return slots_[static_cast<size_t>(id)].state;
}

bool ExpertReader::wait(int id) {
    if (id < 0 || id >= num_buffers_) return false;
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [this, id] {
        int st = slots_[static_cast<size_t>(id)].state;
        return st == 3 || st == 4 || st == 0;
    });
    return slots_[static_cast<size_t>(id)].state == 3;
}

const uint8_t* ExpertReader::data(int id) const {
    if (id < 0 || id >= num_buffers_) return nullptr;
    const Slot& sl = slots_[static_cast<size_t>(id)];
    const uint64_t off = data_offset_ + sl.expert * stride_;
    return sl.buf + (off % kAlign);
}

void ExpertReader::release(int id) {
    if (id < 0 || id >= num_buffers_) return;
    std::lock_guard<std::mutex> lk(mu_);
    slots_[static_cast<size_t>(id)].state = 0;
}

} // namespace agnes
