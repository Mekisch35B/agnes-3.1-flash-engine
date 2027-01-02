#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace agnes {

// Parallel read-ahead for packed expert blocks on disk.
// Keeps a ring of aligned host buffers and worker threads with preads in flight.
// A caller can submit several expert reads, then wait on each one while the
// others read, and upload each block as soon as its read is done.
class ExpertReader {
public:
    ExpertReader() = default;
    ~ExpertReader();
    ExpertReader(const ExpertReader&) = delete;
    ExpertReader& operator=(const ExpertReader&) = delete;

    // Each expert index i lives at data_offset + i * stride in path.
    // Tries direct I/O (O_DIRECT) first and falls back to buffered reads.
    bool open(const std::string& path, uint64_t data_offset, uint64_t total_experts,
              uint64_t stride, int num_threads = 8, int num_buffers = 32,
              std::string* err = nullptr);
    void close();

    // Starts an async read. Returns a request id >= 0, or -1 if the ring is full
    // or the expert index is out of range.
    int request(uint64_t expert_index);
    // Slot state: 0 free, 1 queued, 2 reading, 3 done, 4 read error.
    int status(int id);
    // Waits until the read finishes. Returns false on read error or bad id.
    bool wait(int id);
    // Pointer to the expert bytes. Valid after wait(id) and before release(id).
    const uint8_t* data(int id) const;
    // Returns the request buffer to the ring after the caller copied the data.
    void release(int id);

    uint64_t stride() const { return stride_; }
    bool direct_io() const { return direct_io_; }
    int num_threads() const { return num_threads_; }
    int num_buffers() const { return num_buffers_; }

private:
    struct Slot {
        int state = 0;
        uint64_t expert = 0;
        uint8_t* buf = nullptr;
    };

    void worker_loop();

    int fd_ = -1;
    bool direct_io_ = false;
    uint64_t data_offset_ = 0;
    uint64_t total_experts_ = 0;
    uint64_t stride_ = 0;
    uint64_t file_size_ = 0;
    int num_threads_ = 0;
    int num_buffers_ = 0;

    std::vector<Slot> slots_;
    std::vector<uint8_t*> bufs_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::deque<int> queue_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

} // namespace agnes
