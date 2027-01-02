#include "http_server.hpp"
#include "chat_encoder.hpp"
#include "multimodal.hpp"
#include "webui_html.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace agnes {

HttpServer::HttpServer(AgnesEngine& engine) : engine_(engine) {}

HttpServer::~HttpServer() { stop(); }

HttpServer::InferGuard::InferGuard(HttpServer* s) {
    if (s && s->try_enter_inference()) srv = s;
}

HttpServer::InferGuard::~InferGuard() {
    if (srv) srv->leave_inference();
}

bool HttpServer::try_enter_inference() {
    int cur = infer_slots_.load(std::memory_order_relaxed);
    while (static_cast<size_t>(cur) < max_queue_) {
        if (infer_slots_.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) return true;
    }
    return false;
}

void HttpServer::leave_inference() {
    infer_slots_.fetch_sub(1, std::memory_order_acq_rel);
}

// Extract complete UTF-8 prefix so multi-byte CJK/emoji tokens never split mid-sequence.
static std::string flush_utf8_prefix(std::string& buf) {
    if (buf.empty()) return "";
    size_t valid = buf.size();
    size_t i = 0;
    while (i < buf.size()) {
        unsigned char c = static_cast<unsigned char>(buf[i]);
        size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : ((c & 0xF8) == 0xF0) ? 4 : 1;
        if (i + len > buf.size()) { valid = i; break; }
        i += len;
    }
    std::string out = buf.substr(0, valid);
    buf.erase(0, valid);
    return out;
}

static std::string trim_ows(std::string val) {
    size_t s = val.find_first_not_of(" \t");
    if (s == std::string::npos) return "";
    size_t e = val.find_last_not_of(" \t");
    return val.substr(s, e - s + 1);
}

// True when the client has closed its side of the connection (e.g. pressed Stop).
static bool peer_closed(int fd) {
    char c = 0;
    ssize_t r = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return true;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}

bool HttpServer::start(const std::string& host, int port, std::string* err) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) { if (err) *err = "socket() failed"; return false; }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        addr.sin_addr.s_addr = INADDR_LOOPBACK;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        if (err) *err = std::string("bind() failed: ") + std::strerror(errno);
        ::close(listen_fd_); listen_fd_ = -1;
        return false;
    }
    if (::listen(listen_fd_, 64) < 0) {
        if (err) *err = "listen() failed";
        ::close(listen_fd_); listen_fd_ = -1;
        return false;
    }
    running_.store(true);
    std::printf("Serving Agnes-3.1-Flash API & WebUI on http://%s:%d/\n", host.c_str(), port);
    return true;
}

void HttpServer::stop() {
    running_.store(false);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

void HttpServer::wait_until_stopped() {
    while (running_.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) {
            if (!running_.load()) break;
            continue;
        }
        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            active_clients_++;
        }
        std::thread([this, cfd]() {
            handle_client(cfd);
            ::close(cfd);
            std::lock_guard<std::mutex> lk(clients_mu_);
            if (--active_clients_ == 0) clients_cv_.notify_all();
        }).detach();
    }
    // Wait for in-flight requests before the engine is destroyed.
    std::unique_lock<std::mutex> lk(clients_mu_);
    clients_cv_.wait(lk, [this] { return active_clients_ == 0; });
}

bool HttpServer::send_raw(int fd, const void* data, size_t n) {
    const char* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (r <= 0) return false;
        sent += static_cast<size_t>(r);
    }
    return true;
}

static const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

void HttpServer::send_response(int fd, int status, const std::string& content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text(status) << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    send_raw(fd, hdr.data(), hdr.size());
    if (!body.empty()) send_raw(fd, body.data(), body.size());
}

void HttpServer::send_sse_headers(int fd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_raw(fd, hdr, std::strlen(hdr));
}

void HttpServer::send_sse_event(int fd, const std::string& event, const std::string& data_json) {
    std::string chunk;
    if (!event.empty()) chunk += "event: " + event + "\n";
    chunk += "data: " + data_json + "\n\n";
    send_raw(fd, chunk.data(), chunk.size());
}

// Helper: append text/image content parts from OpenAI or Anthropic content, keeping order.
static void parse_content_into(const JsonValue& c, ChatMessage& cm) {
    if (c.is_str()) {
        cm.content += c.str_val;
        if (!c.str_val.empty()) cm.parts.push_back({false, c.str_val, -1});
        return;
    }
    if (!c.is_arr()) return;
    for (const auto& part : c.arr_val) {
        std::string tp = part.at("type").get_str();
        if (tp == "text" || tp == "input_text") {
            std::string t = part.at("text").get_str();
            cm.content += t;
            if (!t.empty()) cm.parts.push_back({false, t, -1});
        } else if (tp == "image_url" || tp == "input_image") {
            const auto& iu = part.at("image_url");
            std::string uri = iu.is_str() ? iu.str_val : (iu.is_obj() ? iu.at("url").get_str() : "");
            if (!uri.empty()) {
                cm.parts.push_back({true, "", static_cast<int>(cm.image_data_uris.size())});
                cm.image_data_uris.push_back(uri);
            }
        } else if (tp == "image") {
            const auto& src = part.at("source");
            if (src.is_obj() && src.at("type").get_str() == "base64") {
                cm.parts.push_back({true, "", static_cast<int>(cm.image_data_uris.size())});
                cm.image_data_uris.push_back("data:" + src.at("media_type").get_str("image/png") + ";base64," + src.at("data").get_str());
            }
        } else if (tp == "tool_result") {
            parse_content_into(part.at("content"), cm);
        }
    }
}

// Text-only extraction for system prompts (images there are not supported).
static std::string parse_system_text(const JsonValue& c) {
    ChatMessage tmp;
    parse_content_into(c, tmp);
    return tmp.content;
}

// Parse one Anthropic message, preserving thinking blocks and tool_use calls.
static void parse_anthropic_message(const JsonValue& m, ChatMessage& cm) {
    cm.role = m.at("role").get_str("user");
    const auto& c = m.at("content");
    if (!c.is_arr()) {
        parse_content_into(c, cm);
        return;
    }
    JsonValue rest = JsonValue::make_arr();
    for (const auto& part : c.arr_val) {
        std::string tp = part.at("type").get_str();
        if (tp == "thinking") {
            cm.reasoning_content += part.at("thinking").get_str();
            continue;
        }
        if (tp == "tool_use") {
            JsonValue tc = JsonValue::make_obj();
            tc["type"] = JsonValue::make_str("function");
            JsonValue fn = JsonValue::make_obj();
            fn["name"] = part.at("name");
            fn["arguments"] = part.has("input") ? part.at("input") : JsonValue::make_obj();
            tc["function"] = std::move(fn);
            cm.tool_calls.push_back(std::move(tc));
            continue;
        }
        rest.arr_val.push_back(part);
    }
    if (!rest.arr_val.empty()) parse_content_into(rest, cm);
}

static std::vector<ChatMessage> parse_openai_messages(const JsonValue& arr) {
    std::vector<ChatMessage> msgs;
    if (!arr.is_arr()) return msgs;
    for (const auto& m : arr.arr_val) {
        ChatMessage cm;
        cm.role = m.at("role").get_str("user");
        cm.reasoning_content = m.at("reasoning_content").get_str(m.at("reasoning").get_str());
        parse_content_into(m.at("content"), cm);
        if (m.has("tool_calls") && m.at("tool_calls").is_arr()) {
            cm.tool_calls = m.at("tool_calls").arr_val;
        }
        msgs.push_back(std::move(cm));
    }
    return msgs;
}

static bool attach_images_to_params(
    AgnesEngine& engine,
    std::vector<ChatMessage>& msgs,
    GenerateParams& params,
    std::vector<int>& img_token_counts,
    std::vector<std::pair<int, int>>& img_merged_grids,
    std::string* err) {
    for (const auto& m : msgs) {
        for (const auto& uri : m.image_data_uris) {
            VisionResult vr;
            std::string verr;
            if (!engine.vision().encode_data_uri(uri, vr, &verr)) {
                if (err) *err = "image input failed: " + verr;
                return false;
            }
            img_token_counts.push_back(vr.num_merged_tokens);
            img_merged_grids.push_back({vr.grid_h / 2, vr.grid_w / 2});
            params.extra_image_embeds.insert(params.extra_image_embeds.end(),
                                             vr.embeddings.begin(), vr.embeddings.end());
        }
    }
    return true;
}

static void parse_response_format(const JsonValue& req, GenerateParams& gp) {
    if (req.has("response_format")) {
        const JsonValue& rf = req.at("response_format");
        if (rf.is_obj()) {
            std::string t = rf.at("type").get_str("");
            if (t == "json_object" || t == "json_schema") gp.json_mode = true;
        }
    }
    if (req.has("json_mode") && req.at("json_mode").get_bool(false)) gp.json_mode = true;
}

// Default thinking budget per reasoning effort. The model card gives no fixed
// token cap; xhigh needs room for a full plan, so keep a generous cap that the
// engine still limits to leave answer space. Explicit request values override it.
static int default_reasoning_budget(const std::string& eff) {
    if (eff == "off") return 0;
    if (eff == "low") return 512;
    if (eff == "medium") return 1024;
    if (eff == "high") return 2048;
    return 4096; // xhigh
}

static void parse_sampling_penalties(const JsonValue& req, GenerateParams& gp) {
    if (req.has("repeat_penalty")) gp.repeat_penalty = static_cast<float>(req.at("repeat_penalty").get_num(gp.repeat_penalty));
    else if (req.has("repetition_penalty")) gp.repeat_penalty = static_cast<float>(req.at("repetition_penalty").get_num(gp.repeat_penalty));
    if (req.has("frequency_penalty")) gp.frequency_penalty = static_cast<float>(req.at("frequency_penalty").get_num(gp.frequency_penalty));
    if (req.has("presence_penalty")) gp.presence_penalty = static_cast<float>(req.at("presence_penalty").get_num(gp.presence_penalty));
    if (req.has("penalty_last_n")) gp.penalty_last_n = static_cast<int>(req.at("penalty_last_n").get_int(gp.penalty_last_n));
    if (req.has("dry_multiplier")) gp.dry_multiplier = static_cast<float>(req.at("dry_multiplier").get_num(gp.dry_multiplier));
    if (req.has("dry_base")) gp.dry_base = static_cast<float>(req.at("dry_base").get_num(gp.dry_base));
    if (req.has("dry_allowed_length")) gp.dry_allowed_length = static_cast<int>(req.at("dry_allowed_length").get_int(gp.dry_allowed_length));
    if (req.has("dry_penalty_last_n")) gp.dry_penalty_last_n = static_cast<int>(req.at("dry_penalty_last_n").get_int(gp.dry_penalty_last_n));
    if (req.has("reasoning_budget")) gp.reasoning_budget = static_cast<int>(req.at("reasoning_budget").get_int(gp.reasoning_budget));
    else if (req.has("max_thinking_tokens")) gp.reasoning_budget = static_cast<int>(req.at("max_thinking_tokens").get_int(gp.reasoning_budget));
    else if (req.has("thinking")) {
        const JsonValue& th = req.at("thinking");
        if (th.has("budget_tokens")) gp.reasoning_budget = static_cast<int>(th.at("budget_tokens").get_int(gp.reasoning_budget));
    }
}

void HttpServer::handle_openai_chat(int fd, const JsonValue& req) {
    if (!engine_.is_ready()) {
        send_response(fd, 503, "application/json", "{\"error\":{\"message\":\"engine loading\"}}");
        return;
    }
    InferGuard guard(this);
    if (!guard.ok()) {
        send_response(fd, 503, "application/json", "{\"error\":{\"message\":\"server busy, try again\"}}");
        return;
    }
    auto msgs = parse_openai_messages(req.at("messages"));
    JsonValue tools = req.at("tools");
    bool stream = req.at("stream").get_bool(false);

    const auto& ctk = req.at("chat_template_kwargs");
    bool has_en = ctk.has("enable_thinking");
    bool en_th = ctk.at("enable_thinking").get_bool(true);
    std::string req_eff = ctk.at("reasoning_effort").get_str(
        req.at("reasoning_effort").get_str(req.at("reasoning").at("effort").get_str("xhigh")));
    std::string eff = AgnesMoeChatEncoder::normalize_reasoning_effort(req_eff, has_en, en_th);

    GenerateParams gp;
    gp.max_new_tokens = static_cast<int>(req.at("max_tokens").get_int(req.at("max_completion_tokens").get_int(512)));
    gp.temperature = static_cast<float>(req.at("temperature").get_num(0.7));
    gp.top_p = static_cast<float>(req.at("top_p").get_num(0.95));
    gp.top_k = static_cast<int>(req.at("top_k").get_int(20));
    gp.reasoning_budget = default_reasoning_budget(eff);
    parse_sampling_penalties(req, gp);
    parse_response_format(req, gp);
    if (gp.json_mode) eff = "off"; // constrained JSON must not start inside a think block

    // Open the stream early so the client sees headers while the image encodes.
    bool sse_open = false;
    if (stream) { send_sse_headers(fd); sse_open = true; }

    std::vector<int> img_counts;
    std::vector<std::pair<int, int>> img_grids;
    std::string img_err;
    if (!attach_images_to_params(engine_, msgs, gp, img_counts, img_grids, &img_err)) {
        if (sse_open) {
            send_sse_event(fd, "", "{\"error\":{\"message\":" + json_escape(img_err) + "}}");
            const char* done = "data: [DONE]\n\n";
            send_raw(fd, done, std::strlen(done));
        } else {
            send_response(fd, 400, "application/json", "{\"error\":{\"message\":" + json_escape(img_err) + "}}");
        }
        return;
    }
    auto prompt_ids = AgnesMoeChatEncoder::render_tokens(
        engine_.tokenizer(), msgs, tools, true, eff, true, img_counts);
    if (!gp.extra_image_embeds.empty()) {
        build_image_positions(prompt_ids, img_grids, gp.image_token_positions, gp.mrope_positions);
    }

    std::string cid = "chatcmpl-" + std::to_string(now_us());
    int64_t created = static_cast<int64_t>(std::time(nullptr));

    if (stream) {
        bool in_think = (eff != "off");
        bool in_tool = false, had_tool = false;
        int tool_index = 0;
        std::string tool_buf;
        auto emit_tool_call = [&](const ParsedToolCall& tc) {
            JsonValue obj = JsonValue::make_obj();
            obj["id"] = JsonValue::make_str(cid);
            obj["object"] = JsonValue::make_str("chat.completion.chunk");
            obj["created"] = JsonValue::make_num(static_cast<double>(created));
            obj["model"] = JsonValue::make_str("agnes-3.1-flash");
            JsonValue fn = JsonValue::make_obj();
            fn["name"] = JsonValue::make_str(tc.name);
            fn["arguments"] = JsonValue::make_str(tc.arguments_json);
            JsonValue t = JsonValue::make_obj();
            t["index"] = JsonValue::make_num(tool_index++);
            t["id"] = JsonValue::make_str(tc.id);
            t["type"] = JsonValue::make_str("function");
            t["function"] = std::move(fn);
            JsonValue tcs = JsonValue::make_arr();
            tcs.arr_val.push_back(std::move(t));
            JsonValue d = JsonValue::make_obj();
            d["tool_calls"] = std::move(tcs);
            JsonValue ch = JsonValue::make_obj();
            ch["index"] = JsonValue::make_num(0);
            ch["delta"] = std::move(d);
            ch["finish_reason"] = JsonValue::make_null();
            JsonValue chs = JsonValue::make_arr();
            chs.arr_val.push_back(std::move(ch));
            obj["choices"] = std::move(chs);
            send_sse_event(fd, "", json_dump(obj));
        };
        auto emit_tool_xml = [&](const std::string& xml) {
            auto p = AgnesMoeChatEncoder::parse_assistant_response(xml, false);
            for (const auto& tc : p.tool_calls) emit_tool_call(tc);
            if (!p.tool_calls.empty()) had_tool = true;
        };
        auto emit_delta = [&](const std::string& r_delta, const std::string& c_delta, const char* finish, const GenerateStats* st_ptr = nullptr) {
            JsonValue obj = JsonValue::make_obj();
            obj["id"] = JsonValue::make_str(cid);
            obj["object"] = JsonValue::make_str("chat.completion.chunk");
            obj["created"] = JsonValue::make_num(static_cast<double>(created));
            obj["model"] = JsonValue::make_str("agnes-3.1-flash");
            JsonValue ch = JsonValue::make_obj();
            ch["index"] = JsonValue::make_num(0);
            JsonValue d = JsonValue::make_obj();
            if (!r_delta.empty()) d["reasoning_content"] = JsonValue::make_str(r_delta);
            if (!c_delta.empty()) d["content"] = JsonValue::make_str(c_delta);
            ch["delta"] = std::move(d);
            ch["finish_reason"] = finish ? JsonValue::make_str(finish) : JsonValue::make_null();
            JsonValue chs = JsonValue::make_arr();
            chs.arr_val.push_back(std::move(ch));
            obj["choices"] = std::move(chs);
            if (st_ptr) {
                JsonValue u = JsonValue::make_obj();
                u["prompt_tokens"] = JsonValue::make_num(st_ptr->prompt_tokens);
                u["completion_tokens"] = JsonValue::make_num(st_ptr->completion_tokens);
                u["total_tokens"] = JsonValue::make_num(st_ptr->prompt_tokens + st_ptr->completion_tokens);
                u["tokens_per_sec"] = JsonValue::make_num(st_ptr->tokens_per_sec);
                u["ttft_ms"] = JsonValue::make_num(st_ptr->ttft_ms);
                obj["usage"] = std::move(u);
            }
            send_sse_event(fd, "", json_dump(obj));
        };

        // Extract complete UTF-8 prefix so multi-byte CJK/emoji tokens never split mid-sequence
        auto flush_utf8 = flush_utf8_prefix;

        std::string utf8_buf;
        auto st = engine_.generate(prompt_ids, gp, [&](int tid) -> bool {
            if (peer_closed(fd)) return false;
            if (tid == kTokThinkClose) {
                std::string rem = utf8_buf; utf8_buf.clear();
                if (!rem.empty()) emit_delta(in_think ? rem : "", in_think ? "" : rem, nullptr);
                in_think = false;
                return true;
            }
            if (tid == kTokThinkOpen) { in_think = true; return true; }
            if (tid == kTokToolCallOpen) {
                std::string rem = utf8_buf; utf8_buf.clear();
                if (!rem.empty()) emit_delta(in_think ? rem : "", in_think ? "" : rem, nullptr);
                in_tool = true;
                tool_buf = "<tool_call>\n";
                return true;
            }
            if (tid == kTokToolCallClose) {
                if (in_tool) {
                    tool_buf += "</tool_call>";
                    emit_tool_xml(tool_buf);
                    tool_buf.clear();
                    in_tool = false;
                }
                return true;
            }
            if (in_tool) {
                if (!engine_.tokenizer().is_special(tid)) tool_buf += engine_.tokenizer().decode_token(tid);
                return true;
            }
            if (engine_.tokenizer().is_special(tid)) return true;
            utf8_buf += engine_.tokenizer().decode_token(tid);
            std::string ready = flush_utf8(utf8_buf);
            if (!ready.empty()) {
                if (in_think) emit_delta(ready, "", nullptr);
                else emit_delta("", ready, nullptr);
            }
            return true;
        });
        if (!utf8_buf.empty()) {
            if (in_think) emit_delta(utf8_buf, "", nullptr);
            else emit_delta("", utf8_buf, nullptr);
        }
        if (in_tool && !tool_buf.empty()) {
            tool_buf += "</tool_call>";
            emit_tool_xml(tool_buf);
        }
        emit_delta("", "", had_tool ? "tool_calls" : st.finish_reason.c_str(), &st);
        const char* done = "data: [DONE]\n\n";
        send_raw(fd, done, std::strlen(done));
        return;
    }

    std::string raw_out;
    auto st = engine_.generate(prompt_ids, gp, [&](int tid) -> bool {
        if (peer_closed(fd)) return false;
        raw_out += engine_.tokenizer().decode_token(tid);
        return true;
    });
    auto parsed = AgnesMoeChatEncoder::parse_assistant_response(raw_out, eff != "off");

    JsonValue resp = JsonValue::make_obj();
    resp["id"] = JsonValue::make_str(cid);
    resp["object"] = JsonValue::make_str("chat.completion");
    resp["created"] = JsonValue::make_num(static_cast<double>(created));
    resp["model"] = JsonValue::make_str("agnes-3.1-flash");

    JsonValue msg = JsonValue::make_obj();
    msg["role"] = JsonValue::make_str("assistant");
    msg["content"] = JsonValue::make_str(parsed.content);
    if (!parsed.reasoning_content.empty()) msg["reasoning_content"] = JsonValue::make_str(parsed.reasoning_content);
    if (!parsed.tool_calls.empty()) {
        JsonValue tcs = JsonValue::make_arr();
        for (const auto& tc : parsed.tool_calls) {
            JsonValue o = JsonValue::make_obj();
            o["id"] = JsonValue::make_str(tc.id);
            o["type"] = JsonValue::make_str("function");
            JsonValue fn = JsonValue::make_obj();
            fn["name"] = JsonValue::make_str(tc.name);
            fn["arguments"] = JsonValue::make_str(tc.arguments_json);
            o["function"] = std::move(fn);
            tcs.arr_val.push_back(std::move(o));
        }
        msg["tool_calls"] = std::move(tcs);
    }

    JsonValue ch = JsonValue::make_obj();
    ch["index"] = JsonValue::make_num(0);
    ch["message"] = std::move(msg);
    ch["finish_reason"] = JsonValue::make_str(parsed.tool_calls.empty() ? st.finish_reason : "tool_calls");
    JsonValue chs = JsonValue::make_arr();
    chs.arr_val.push_back(std::move(ch));
    resp["choices"] = std::move(chs);

    JsonValue usage = JsonValue::make_obj();
    usage["prompt_tokens"] = JsonValue::make_num(st.prompt_tokens);
    usage["completion_tokens"] = JsonValue::make_num(st.completion_tokens);
    usage["total_tokens"] = JsonValue::make_num(st.prompt_tokens + st.completion_tokens);
    resp["usage"] = std::move(usage);

    send_response(fd, 200, "application/json", json_dump(resp));
}

void HttpServer::handle_openai_completions(int fd, const JsonValue& req) {
    if (!engine_.is_ready()) {
        send_response(fd, 503, "application/json", "{\"error\":{\"message\":\"engine loading\"}}");
        return;
    }
    InferGuard guard(this);
    if (!guard.ok()) {
        send_response(fd, 503, "application/json", "{\"error\":{\"message\":\"server busy, try again\"}}");
        return;
    }
    std::string prompt = req.at("prompt").get_str();
    auto ids = engine_.tokenizer().tokenize_segment(prompt, true);
    GenerateParams gp;
    gp.max_new_tokens = static_cast<int>(req.at("max_tokens").get_int(256));
    gp.temperature = static_cast<float>(req.at("temperature").get_num(0.7));
    gp.top_p = static_cast<float>(req.at("top_p").get_num(0.95));
    parse_sampling_penalties(req, gp);
    parse_response_format(req, gp);
    bool stream = req.at("stream").get_bool(false);
    std::string cid = "cmpl-" + std::to_string(now_us());

    if (stream) {
        send_sse_headers(fd);
        auto st = engine_.generate(ids, gp, [&](int tid) -> bool {
            if (peer_closed(fd)) return false;
            if (engine_.tokenizer().is_special(tid)) return true;
            JsonValue o = JsonValue::make_obj();
            o["id"] = JsonValue::make_str(cid);
            o["object"] = JsonValue::make_str("text_completion");
            o["model"] = JsonValue::make_str("agnes-3.1-flash");
            JsonValue ch = JsonValue::make_obj();
            ch["index"] = JsonValue::make_num(0);
            ch["text"] = JsonValue::make_str(engine_.tokenizer().decode_token(tid));
            ch["finish_reason"] = JsonValue::make_null();
            JsonValue arr = JsonValue::make_arr(); arr.arr_val.push_back(std::move(ch));
            o["choices"] = std::move(arr);
            send_sse_event(fd, "", json_dump(o));
            return true;
        });
        (void)st;
        const char* done = "data: [DONE]\n\n";
        send_raw(fd, done, std::strlen(done));
        return;
    }

    std::string out;
    auto st = engine_.generate(ids, gp, [&](int tid) -> bool {
        if (peer_closed(fd)) return false;
        if (!engine_.tokenizer().is_special(tid)) out += engine_.tokenizer().decode_token(tid);
        return true;
    });
    JsonValue o = JsonValue::make_obj();
    o["id"] = JsonValue::make_str(cid);
    o["object"] = JsonValue::make_str("text_completion");
    o["model"] = JsonValue::make_str("agnes-3.1-flash");
    JsonValue ch = JsonValue::make_obj();
    ch["index"] = JsonValue::make_num(0);
    ch["text"] = JsonValue::make_str(out);
    ch["finish_reason"] = JsonValue::make_str(st.finish_reason);
    JsonValue arr = JsonValue::make_arr(); arr.arr_val.push_back(std::move(ch));
    o["choices"] = std::move(arr);
    send_response(fd, 200, "application/json", json_dump(o));
}

void HttpServer::handle_anthropic_messages(int fd, const JsonValue& req) {
    if (!engine_.is_ready()) {
        send_response(fd, 503, "application/json", "{\"error\":{\"message\":\"engine loading\"}}");
        return;
    }
    InferGuard guard(this);
    if (!guard.ok()) {
        send_response(fd, 503, "application/json", "{\"error\":{\"message\":\"server busy, try again\"}}");
        return;
    }
    std::vector<ChatMessage> msgs;
    if (req.has("system")) {
        ChatMessage sm; sm.role = "system";
        sm.content = parse_system_text(req.at("system"));
        if (!sm.content.empty()) msgs.push_back(std::move(sm));
    }
    if (req.at("messages").is_arr()) {
        for (const auto& m : req.at("messages").arr_val) {
            ChatMessage cm;
            parse_anthropic_message(m, cm);
            msgs.push_back(std::move(cm));
        }
    }
    bool stream = req.at("stream").get_bool(false);
    bool think_on = req.at("thinking").at("type").get_str("disabled") == "enabled";
    std::string eff = think_on ? "high" : "off";

    GenerateParams gp;
    gp.reasoning_budget = default_reasoning_budget(eff);
    gp.max_new_tokens = static_cast<int>(req.at("max_tokens").get_int(512));
    gp.temperature = static_cast<float>(req.at("temperature").get_num(0.7));
    parse_sampling_penalties(req, gp);
    parse_response_format(req, gp);
    if (gp.json_mode) eff = "off";
    bool sse_open = false;
    if (stream) { send_sse_headers(fd); sse_open = true; }
    std::vector<int> img_counts;
    std::vector<std::pair<int, int>> img_grids;
    std::string img_err;
    if (!attach_images_to_params(engine_, msgs, gp, img_counts, img_grids, &img_err)) {
        if (sse_open) {
            send_sse_event(fd, "error", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":" + json_escape(img_err) + "}}");
        } else {
            send_response(fd, 400, "application/json", "{\"error\":{\"message\":" + json_escape(img_err) + "}}");
        }
        return;
    }
    auto prompt_ids = AgnesMoeChatEncoder::render_tokens(
        engine_.tokenizer(), msgs, req.at("tools"), true, eff, true, img_counts);
    if (!gp.extra_image_embeds.empty()) {
        build_image_positions(prompt_ids, img_grids, gp.image_token_positions, gp.mrope_positions);
    }

    std::string mid = "msg_" + std::to_string(now_us());

    if (stream) {
        JsonValue ms = JsonValue::make_obj();
        ms["type"] = JsonValue::make_str("message_start");
        JsonValue mobj = JsonValue::make_obj();
        mobj["id"] = JsonValue::make_str(mid);
        mobj["type"] = JsonValue::make_str("message");
        mobj["role"] = JsonValue::make_str("assistant");
        mobj["model"] = JsonValue::make_str("agnes-3.1-flash");
        mobj["content"] = JsonValue::make_arr();
        JsonValue musage = JsonValue::make_obj();
        musage["input_tokens"] = JsonValue::make_num(static_cast<double>(prompt_ids.size()));
        musage["output_tokens"] = JsonValue::make_num(0);
        mobj["usage"] = std::move(musage);
        ms["message"] = std::move(mobj);
        send_sse_event(fd, "message_start", json_dump(ms));

        int idx = 0;
        auto send_block_start = [&](JsonValue cb) {
            JsonValue b = JsonValue::make_obj();
            b["type"] = JsonValue::make_str("content_block_start");
            b["index"] = JsonValue::make_num(idx);
            b["content_block"] = std::move(cb);
            send_sse_event(fd, "content_block_start", json_dump(b));
        };
        auto start_plain = [&](const char* kind) {
            JsonValue cb = JsonValue::make_obj();
            cb["type"] = JsonValue::make_str(kind);
            if (std::strcmp(kind, "thinking") == 0) cb["thinking"] = JsonValue::make_str("");
            else cb["text"] = JsonValue::make_str("");
            send_block_start(std::move(cb));
        };
        auto delta_block = [&](JsonValue delta) {
            JsonValue d = JsonValue::make_obj();
            d["type"] = JsonValue::make_str("content_block_delta");
            d["index"] = JsonValue::make_num(idx);
            d["delta"] = std::move(delta);
            send_sse_event(fd, "content_block_delta", json_dump(d));
        };
        auto stop_block = [&]() {
            JsonValue b = JsonValue::make_obj();
            b["type"] = JsonValue::make_str("content_block_stop");
            b["index"] = JsonValue::make_num(idx);
            idx++;
            send_sse_event(fd, "content_block_stop", json_dump(b));
        };
        auto emit_tool_xml = [&](const std::string& xml, bool& had_tool) {
            auto p = AgnesMoeChatEncoder::parse_assistant_response(xml, false);
            for (const auto& tc : p.tool_calls) {
                JsonValue cb = JsonValue::make_obj();
                cb["type"] = JsonValue::make_str("tool_use");
                cb["id"] = JsonValue::make_str(tc.id);
                cb["name"] = JsonValue::make_str(tc.name);
                cb["input"] = JsonValue::make_obj();
                send_block_start(std::move(cb));
                JsonValue dt = JsonValue::make_obj();
                dt["type"] = JsonValue::make_str("input_json_delta");
                dt["partial_json"] = JsonValue::make_str(tc.arguments_json);
                delta_block(std::move(dt));
                stop_block();
                had_tool = true;
            }
        };
        auto flush_utf8 = flush_utf8_prefix;

        bool in_think = think_on;
        bool think_open = false, text_open = false, in_tool = false, had_tool = false;
        std::string utf8_buf, tool_buf;
        auto close_text_blocks = [&]() {
            if (think_open) { stop_block(); think_open = false; }
            if (text_open) { stop_block(); text_open = false; }
        };
        auto flush_text_ready = [&](const std::string& ready) {
            if (ready.empty()) return;
            if (in_think) {
                if (!think_open) { start_plain("thinking"); think_open = true; }
                JsonValue dt = JsonValue::make_obj();
                dt["type"] = JsonValue::make_str("thinking_delta");
                dt["thinking"] = JsonValue::make_str(ready);
                delta_block(std::move(dt));
            } else {
                if (!text_open) { start_plain("text"); text_open = true; }
                JsonValue dt = JsonValue::make_obj();
                dt["type"] = JsonValue::make_str("text_delta");
                dt["text"] = JsonValue::make_str(ready);
                delta_block(std::move(dt));
            }
        };
        auto st = engine_.generate(prompt_ids, gp, [&](int tid) -> bool {
            if (peer_closed(fd)) return false;
            if (tid == kTokThinkClose) {
                std::string rem = flush_utf8(utf8_buf);
                flush_text_ready(rem);
                if (think_open) { stop_block(); think_open = false; }
                in_think = false;
                return true;
            }
            if (tid == kTokThinkOpen) { in_think = true; return true; }
            if (tid == kTokToolCallOpen) {
                std::string rem = flush_utf8(utf8_buf);
                flush_text_ready(rem);
                close_text_blocks();
                in_tool = true;
                tool_buf = "<tool_call>\n";
                return true;
            }
            if (tid == kTokToolCallClose) {
                if (in_tool) {
                    tool_buf += "</tool_call>";
                    emit_tool_xml(tool_buf, had_tool);
                    tool_buf.clear();
                    in_tool = false;
                }
                return true;
            }
            if (in_tool) {
                if (!engine_.tokenizer().is_special(tid)) tool_buf += engine_.tokenizer().decode_token(tid);
                return true;
            }
            if (engine_.tokenizer().is_special(tid)) return true;
            utf8_buf += engine_.tokenizer().decode_token(tid);
            std::string ready = flush_utf8(utf8_buf);
            flush_text_ready(ready);
            return true;
        });
        std::string rem = flush_utf8(utf8_buf);
        flush_text_ready(rem);
        if (in_tool && !tool_buf.empty()) { tool_buf += "</tool_call>"; emit_tool_xml(tool_buf, had_tool); }
        close_text_blocks();
        JsonValue md = JsonValue::make_obj();
        md["type"] = JsonValue::make_str("message_delta");
        JsonValue dd = JsonValue::make_obj();
        dd["stop_reason"] = JsonValue::make_str(had_tool ? "tool_use"
                                                  : (st.finish_reason == "length" ? "max_tokens" : "end_turn"));
        dd["stop_sequence"] = JsonValue::make_null();
        md["delta"] = std::move(dd);
        JsonValue u = JsonValue::make_obj();
        u["input_tokens"] = JsonValue::make_num(st.prompt_tokens);
        u["output_tokens"] = JsonValue::make_num(st.completion_tokens);
        md["usage"] = std::move(u);
        send_sse_event(fd, "message_delta", json_dump(md));
        send_sse_event(fd, "message_stop", "{\"type\":\"message_stop\"}");
        return;
    }

    std::string raw;
    auto st = engine_.generate(prompt_ids, gp, [&](int tid) -> bool {
        if (peer_closed(fd)) return false;
        raw += engine_.tokenizer().decode_token(tid);
        return true;
    });
    auto parsed = AgnesMoeChatEncoder::parse_assistant_response(raw, think_on);
    JsonValue content = JsonValue::make_arr();
    if (!parsed.reasoning_content.empty()) {
        JsonValue tb = JsonValue::make_obj();
        tb["type"] = JsonValue::make_str("thinking");
        tb["thinking"] = JsonValue::make_str(parsed.reasoning_content);
        content.arr_val.push_back(std::move(tb));
    }
    JsonValue tx = JsonValue::make_obj();
    tx["type"] = JsonValue::make_str("text");
    tx["text"] = JsonValue::make_str(parsed.content);
    content.arr_val.push_back(std::move(tx));
    for (const auto& tc : parsed.tool_calls) {
        JsonValue tu = JsonValue::make_obj();
        tu["type"] = JsonValue::make_str("tool_use");
        tu["id"] = JsonValue::make_str(tc.id);
        tu["name"] = JsonValue::make_str(tc.name);
        JsonValue inp; if (!json_parse(tc.arguments_json, inp)) inp = JsonValue::make_obj();
        tu["input"] = std::move(inp);
        content.arr_val.push_back(std::move(tu));
    }

    JsonValue resp = JsonValue::make_obj();
    resp["id"] = JsonValue::make_str(mid);
    resp["type"] = JsonValue::make_str("message");
    resp["role"] = JsonValue::make_str("assistant");
    resp["model"] = JsonValue::make_str("agnes-3.1-flash");
    resp["content"] = std::move(content);
    resp["stop_reason"] = JsonValue::make_str(!parsed.tool_calls.empty() ? "tool_use"
                                              : (st.finish_reason == "length" ? "max_tokens" : "end_turn"));
    JsonValue u = JsonValue::make_obj();
    u["input_tokens"] = JsonValue::make_num(st.prompt_tokens);
    u["output_tokens"] = JsonValue::make_num(st.completion_tokens);
    resp["usage"] = std::move(u);
    send_response(fd, 200, "application/json", json_dump(resp));
}

void HttpServer::handle_anthropic_count_tokens(int fd, const JsonValue& req) {
    if (!engine_.is_ready()) {
        send_response(fd, 503, "application/json", "{\"error\":{\"message\":\"engine loading\"}}");
        return;
    }
    std::vector<ChatMessage> msgs;
    if (req.has("system")) {
        ChatMessage sm; sm.role = "system";
        sm.content = parse_system_text(req.at("system"));
        if (!sm.content.empty()) msgs.push_back(std::move(sm));
    }
    if (req.at("messages").is_arr()) {
        for (const auto& m : req.at("messages").arr_val) {
            ChatMessage cm;
            parse_anthropic_message(m, cm);
            msgs.push_back(std::move(cm));
        }
    }
    bool think_on = req.at("thinking").at("type").get_str("disabled") == "enabled";
    std::string eff = think_on ? "high" : "off";
    auto prompt_ids = AgnesMoeChatEncoder::render_tokens(
        engine_.tokenizer(), msgs, req.at("tools"), true, eff, true, {});
    JsonValue resp = JsonValue::make_obj();
    resp["input_tokens"] = JsonValue::make_num(static_cast<double>(prompt_ids.size()));
    send_response(fd, 200, "application/json", json_dump(resp));
}

void HttpServer::handle_responses_api(int fd, const JsonValue& req) {
    if (!engine_.is_ready()) {
        send_response(fd, 503, "application/json", "{\"error\":{\"message\":\"engine loading\"}}");
        return;
    }
    InferGuard guard(this);
    if (!guard.ok()) {
        send_response(fd, 503, "application/json", "{\"error\":{\"message\":\"server busy, try again\"}}");
        return;
    }
    std::vector<ChatMessage> msgs;
    if (req.has("instructions") && req.at("instructions").is_str()) {
        msgs.push_back({"system", req.at("instructions").str_val, "", {}, {}});
    }
    const auto& inp = req.at("input");
    if (inp.is_str()) {
        msgs.push_back({"user", inp.str_val, "", {}, {}});
    } else if (inp.is_arr()) {
        for (const auto& item : inp.arr_val) {
            ChatMessage cm; cm.role = item.at("role").get_str("user");
            parse_content_into(item.at("content"), cm);
            msgs.push_back(std::move(cm));
        }
    }
    std::string eff = AgnesMoeChatEncoder::normalize_reasoning_effort(
        req.at("reasoning").at("effort").get_str("xhigh"), false, true);
    GenerateParams gp;
    gp.reasoning_budget = default_reasoning_budget(eff);
    gp.max_new_tokens = static_cast<int>(req.at("max_output_tokens").get_int(512));
    gp.temperature = static_cast<float>(req.at("temperature").get_num(0.7));
    parse_sampling_penalties(req, gp);
    parse_response_format(req, gp);
    if (gp.json_mode) eff = "off";
    bool stream = req.at("stream").get_bool(false);

    bool sse_open = false;
    if (stream) { send_sse_headers(fd); sse_open = true; }
    std::vector<int> img_counts;
    std::vector<std::pair<int, int>> img_grids;
    std::string img_err;
    if (!attach_images_to_params(engine_, msgs, gp, img_counts, img_grids, &img_err)) {
        if (sse_open) {
            send_sse_event(fd, "error", "{\"type\":\"error\",\"error\":{\"message\":" + json_escape(img_err) + "}}");
        } else {
            send_response(fd, 400, "application/json", "{\"error\":{\"message\":" + json_escape(img_err) + "}}");
        }
        return;
    }
    auto prompt_ids = AgnesMoeChatEncoder::render_tokens(
        engine_.tokenizer(), msgs, req.at("tools"), true, eff, true, img_counts);
    if (!gp.extra_image_embeds.empty()) {
        build_image_positions(prompt_ids, img_grids, gp.image_token_positions, gp.mrope_positions);
    }
    std::string rid = "resp_" + std::to_string(now_us());

    if (stream) {
        bool in_think = (eff != "off");
        bool in_tool = false;
        std::string utf8_buf;
        auto emit_delta = [&](const std::string& text, bool reasoning) {
            if (text.empty()) return;
            JsonValue ev = JsonValue::make_obj();
            ev["type"] = JsonValue::make_str(reasoning ? "response.reasoning.delta" : "response.output_text.delta");
            ev["delta"] = JsonValue::make_str(text);
            send_sse_event(fd, ev.at("type").str_val, json_dump(ev));
        };
        engine_.generate(prompt_ids, gp, [&](int tid) -> bool {
            if (peer_closed(fd)) return false;
            if (tid == kTokThinkClose) {
                emit_delta(utf8_buf, in_think);
                utf8_buf.clear();
                in_think = false;
                return true;
            }
            if (tid == kTokThinkOpen) {
                emit_delta(utf8_buf, in_think);
                utf8_buf.clear();
                in_think = true;
                return true;
            }
            if (tid == kTokToolCallOpen) {
                emit_delta(utf8_buf, in_think);
                utf8_buf.clear();
                in_tool = true;
                return true;
            }
            if (tid == kTokToolCallClose) {
                in_tool = false;
                return true;
            }
            if (in_tool || engine_.tokenizer().is_special(tid)) return true;
            utf8_buf += engine_.tokenizer().decode_token(tid);
            std::string ready = flush_utf8_prefix(utf8_buf);
            emit_delta(ready, in_think);
            return true;
        });
        if (!utf8_buf.empty()) emit_delta(utf8_buf, in_think);
        send_sse_event(fd, "response.completed", "{\"type\":\"response.completed\",\"id\":" + json_escape(rid) + "}");
        return;
    }

    std::string raw;
    auto st = engine_.generate(prompt_ids, gp, [&](int tid) -> bool {
        if (peer_closed(fd)) return false;
        raw += engine_.tokenizer().decode_token(tid);
        return true;
    });
    auto parsed = AgnesMoeChatEncoder::parse_assistant_response(raw, eff != "off");
    JsonValue resp = JsonValue::make_obj();
    resp["id"] = JsonValue::make_str(rid);
    resp["object"] = JsonValue::make_str("response");
    resp["model"] = JsonValue::make_str("agnes-3.1-flash");
    resp["status"] = JsonValue::make_str("completed");
    resp["output_text"] = JsonValue::make_str(parsed.content);
    JsonValue out = JsonValue::make_arr();
    JsonValue msg = JsonValue::make_obj();
    msg["type"] = JsonValue::make_str("message");
    msg["role"] = JsonValue::make_str("assistant");
    JsonValue c = JsonValue::make_arr();
    JsonValue t = JsonValue::make_obj();
    t["type"] = JsonValue::make_str("output_text");
    t["text"] = JsonValue::make_str(parsed.content);
    c.arr_val.push_back(std::move(t));
    msg["content"] = std::move(c);
    out.arr_val.push_back(std::move(msg));
    resp["output"] = std::move(out);
    JsonValue usage = JsonValue::make_obj();
    usage["input_tokens"] = JsonValue::make_num(st.prompt_tokens);
    usage["output_tokens"] = JsonValue::make_num(st.completion_tokens);
    resp["usage"] = std::move(usage);
    send_response(fd, 200, "application/json", json_dump(resp));
}

void HttpServer::handle_telemetry_stream(int fd) {
    send_sse_headers(fd);
    while (running_.load()) {
        std::string payload = json_dump(engine_.telemetry_json());
        std::string chunk = "data: " + payload + "\n\n";
        if (!send_raw(fd, chunk.data(), chunk.size())) break;
        ::usleep(500000); // 500 ms live refresh
    }
}

void HttpServer::handle_client(int fd) {
    // Prevent slow/stalled clients from tying up a detached handler thread indefinitely.
    struct timeval rcv_to {};
    rcv_to.tv_sec = 30;
    rcv_to.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));

    std::string req_buf;
    req_buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while ((hdr_end = req_buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return;
        req_buf.append(tmp, static_cast<size_t>(r));
        if (req_buf.size() > (64ULL << 20)) return;
    }

    std::string header = req_buf.substr(0, hdr_end);
    std::string body = req_buf.substr(hdr_end + 4);

    // Parse request line
    size_t line_end = header.find("\r\n");
    std::string req_line = header.substr(0, line_end);
    std::istringstream iss(req_line);
    std::string method, path;
    iss >> method >> path;
    size_t qpos = path.find('?');
    std::string query_api_key;
    if (qpos != std::string::npos) {
        std::string query = path.substr(qpos + 1);
        size_t pos = 0;
        while (pos < query.size()) {
            size_t amp = query.find('&', pos);
            std::string part = query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
            if (part.compare(0, 8, "api_key=") == 0) {
                query_api_key = part.substr(8);
                break;
            }
            if (amp == std::string::npos) break;
            pos = amp + 1;
        }
        path = path.substr(0, qpos);
    }

    if (method == "OPTIONS") {
        send_response(fd, 200, "text/plain", "");
        return;
    }

    // Parse Content-Length (HTTP header names are case-insensitive).
    size_t content_len = 0;
    bool has_content_len = false;
    std::string auth_bearer, auth_x_api_key;
    {
        size_t p = 0;
        while (p < header.size()) {
            size_t eol = header.find("\r\n", p);
            if (eol == std::string::npos) eol = header.size();
            std::string line = header.substr(p, eol - p);
            p = (eol == header.size()) ? header.size() : eol + 2;
            size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string name = line.substr(0, colon);
            for (char& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (name == "content-length") {
                const char* val = line.c_str() + colon + 1;
                char* endp = nullptr;
                unsigned long long n = std::strtoull(val, &endp, 10);
                if (endp == val) {
                    send_response(fd, 400, "application/json", "{\"error\":{\"message\":\"invalid Content-Length\"}}");
                    return;
                }
                content_len = static_cast<size_t>(n);
                has_content_len = true;
            } else if (name == "authorization") {
                std::string val = trim_ows(line.substr(colon + 1));
                if (val.size() > 7 && (val.compare(0, 7, "Bearer ") == 0 || val.compare(0, 7, "bearer ") == 0)) {
                    auth_bearer = trim_ows(val.substr(7));
                }
            } else if (name == "x-api-key") {
                auth_x_api_key = trim_ows(line.substr(colon + 1));
            }
        }
    }
    if (has_content_len && content_len > (64ULL << 20)) {
        send_response(fd, 400, "application/json", "{\"error\":{\"message\":\"request body too large\"}}");
        return;
    }
    while (body.size() < content_len) {
        ssize_t r = ::recv(fd, tmp, std::min<size_t>(sizeof(tmp), content_len - body.size()), 0);
        if (r <= 0) break;
        body.append(tmp, static_cast<size_t>(r));
    }
    if (content_len > 0 && body.size() > content_len) body.resize(content_len);

    // Optional API-key check (set --api-key or AGNES_API_KEY). Health checks and
    // the WebUI page stay open; the WebUI passes ?api_key=KEY to its own fetches.
    if (!api_key_.empty()) {
        bool is_open = method == "GET" && (path == "/" || path == "/index.html" ||
            path == "/health" || path == "/healthz" || path == "/ready" || path == "/readyz");
        bool ok = auth_bearer == api_key_ || auth_x_api_key == api_key_ || query_api_key == api_key_;
        if (!is_open && !ok) {
            send_response(fd, 401, "application/json", "{\"error\":{\"message\":\"unauthorized (set Authorization: Bearer KEY)\"}}");
            return;
        }
    }

    // Built-in WebUI
    if (method == "GET" && (path == "/" || path == "/index.html")) {
        send_response(fd, 200, "text/html; charset=utf-8", kWebUiHtml);
        return;
    }

    // Strata-parity health/readiness/info/metrics
    if (method == "GET" && (path == "/health" || path == "/healthz" || path == "/ready" || path == "/readyz")) {
        bool ok = engine_.is_ready();
        send_response(fd, ok ? 200 : 503, "application/json",
                      ok ? "{\"status\":\"ok\",\"model\":\"agnes-3.1-flash\",\"ready\":true}"
                         : "{\"status\":\"loading\",\"ready\":false}");
        return;
    }
    if (method == "GET" && (path == "/api/info" || path == "/v1/status" || path == "/api/status")) {
        send_response(fd, 200, "application/json", json_dump(engine_.info_json()));
        return;
    }
    if (method == "GET" && (path == "/metrics" || path == "/v1/metrics" || path == "/api/telemetry")) {
        send_response(fd, 200, "application/json", json_dump(engine_.telemetry_json()));
        return;
    }
    if (method == "GET" && path == "/api/telemetry/stream") {
        handle_telemetry_stream(fd);
        return;
    }
    if (method == "GET" && path == "/v1/models") {
        JsonValue r = JsonValue::make_obj();
        r["object"] = JsonValue::make_str("list");
        JsonValue arr = JsonValue::make_arr();
        JsonValue m = JsonValue::make_obj();
        m["id"] = JsonValue::make_str("agnes-3.1-flash");
        m["object"] = JsonValue::make_str("model");
        m["owned_by"] = JsonValue::make_str("agnes-ai");
        arr.arr_val.push_back(std::move(m));
        r["data"] = std::move(arr);
        send_response(fd, 200, "application/json", json_dump(r));
        return;
    }

    // Profile & MTP quick controls
    if (method == "GET" && path == "/api/profile") {
        send_response(fd, 200, "application/json", json_dump(engine_.residency().to_profile_json(16)));
        return;
    }
    if (method == "POST" && path == "/api/profile/save") {
        std::string err;
        bool ok = engine_.save_profile(&err);
        send_response(fd, ok ? 200 : 500, "application/json",
                      ok ? "{\"ok\":true}" : ("{\"ok\":false,\"error\":" + json_escape(err) + "}"));
        return;
    }
    if (method == "POST" && path == "/api/profile/reset") {
        engine_.reset_profile();
        send_response(fd, 200, "application/json", "{\"ok\":true}");
        return;
    }
    if (method == "POST" && path == "/api/control/mtp") {
        JsonValue req; json_parse(body, req);
        std::string mode = req.at("mode").get_str("auto");
        if (mode == "on") engine_.mtp_gate().set_mode(MtpMode::On);
        else if (mode == "off") engine_.mtp_gate().set_mode(MtpMode::Off);
        else engine_.mtp_gate().set_mode(MtpMode::Auto);
        if (req.has("max_draft_len")) {
            engine_.mtp_gate().set_max_draft_len(static_cast<int>(req.at("max_draft_len").get_int(2)));
        }
        send_response(fd, 200, "application/json", "{\"ok\":true,\"mode\":" + json_escape(mode) + "}");
        return;
    }
    if (method == "POST" && path == "/api/control/vision") {
        JsonValue req; json_parse(body, req);
        bool unload = req.at("unload").get_bool(false);
        bool clear = req.at("clear_cache").get_bool(false);
        if (unload) engine_.vision().unload();
        if (clear) engine_.vision().clear_cache();
        JsonValue r = JsonValue::make_obj();
        r["ok"] = JsonValue::make_bool(true);
        r["loaded"] = JsonValue::make_bool(engine_.vision().is_loaded());
        r["cached_images"] = JsonValue::make_num(static_cast<double>(engine_.vision().cached_images()));
        send_response(fd, 200, "application/json", json_dump(r));
        return;
    }

    // Inference APIs
    if (method == "POST") {
        JsonValue req;
        std::string jerr;
        if (!json_parse(body, req, &jerr)) {
            send_response(fd, 400, "application/json", "{\"error\":{\"message\":" + json_escape(jerr) + "}}");
            return;
        }
        if (path == "/v1/chat/completions") { handle_openai_chat(fd, req); return; }
        if (path == "/v1/completions") { handle_openai_completions(fd, req); return; }
        if (path == "/v1/messages/count_tokens") { handle_anthropic_count_tokens(fd, req); return; }
        if (path == "/v1/messages") { handle_anthropic_messages(fd, req); return; }
        if (path == "/v1/responses") { handle_responses_api(fd, req); return; }
    }

    send_response(fd, 404, "application/json", "{\"error\":\"not found\"}");
}

} // namespace agnes
