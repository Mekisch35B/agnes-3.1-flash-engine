#pragma once

#include "engine.hpp"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>

namespace agnes {

class HttpServer {
public:
    explicit HttpServer(AgnesEngine& engine);
    ~HttpServer();

    bool start(const std::string& host, int port, std::string* err = nullptr);
    void stop();
    void wait_until_stopped();
    void set_api_key(const std::string& key) { api_key_ = key; }
    void set_max_queue(size_t n) { if (n > 0) max_queue_ = n; }

private:
    struct InferGuard {
        HttpServer* srv = nullptr;
        explicit InferGuard(HttpServer* s);
        bool ok() const { return srv != nullptr; }
        ~InferGuard();
    };
    bool try_enter_inference();
    void leave_inference();

    AgnesEngine& engine_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::mutex clients_mu_;
    std::condition_variable clients_cv_;
    int active_clients_ = 0;
    std::string api_key_; // empty = no authentication
    size_t max_queue_ = 8; // max inference requests waiting or running
    std::atomic<int> infer_slots_{0};

    void handle_client(int fd);
    void send_response(int fd, int status, const std::string& content_type, const std::string& body);
    void send_sse_headers(int fd);
    bool send_raw(int fd, const void* data, size_t n);
    void send_sse_event(int fd, const std::string& event, const std::string& data_json);

    // Endpoint handlers
    void handle_openai_chat(int fd, const JsonValue& req);
    void handle_openai_completions(int fd, const JsonValue& req);
    void handle_anthropic_messages(int fd, const JsonValue& req);
    void handle_anthropic_count_tokens(int fd, const JsonValue& req);
    void handle_responses_api(int fd, const JsonValue& req);
    void handle_telemetry_stream(int fd);
};

} // namespace agnes
