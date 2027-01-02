#include "engine.hpp"
#include "http_server.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>

static agnes::HttpServer* g_server = nullptr;

// Only do async-signal-safe work here. Profile saving happens in main()
// after wait_until_stopped() returns, outside signal context.
static void on_signal(int) {
    if (g_server) g_server->stop();
}

int main(int argc, char** argv) {
    agnes::EngineConfig cfg;
    if (const char* v = std::getenv("AGNES_MODEL_DIR")) cfg.model_dir = v;
    if (const char* v = std::getenv("AGNES_PACK_DIR")) cfg.pack_dir = v;
    if (const char* v = std::getenv("AGNES_PROMPT_CACHE_SLOTS")) cfg.prompt_cache_slots = std::atoi(v);
    if (const char* v = std::getenv("AGNES_EXPERT_RAM_SLOTS")) cfg.expert_ram_slots = std::atoi(v);
    if (const char* v = std::getenv("AGNES_PREFILL_CHUNK")) cfg.prefill_batch_max = std::atoi(v);
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string warm_prefix_file;
    std::string prompt_cache_file = std::getenv("AGNES_PROMPT_CACHE_FILE") ? std::getenv("AGNES_PROMPT_CACHE_FILE") : "";
    std::string api_key = std::getenv("AGNES_API_KEY") ? std::getenv("AGNES_API_KEY") : "";
    long long env_max_queue = 8;
    if (const char* v = std::getenv("AGNES_MAX_QUEUE")) env_max_queue = std::atoll(v);
    size_t max_queue = static_cast<size_t>(env_max_queue > 0 ? env_max_queue : 1);
    auto prefix_cache_path = []() -> std::string {
        const char* home = std::getenv("HOME");
        return std::string(home ? home : ".") + "/.cache/agnes/claude_prefix.bin";
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (a == "--pack-dir" && i + 1 < argc) cfg.pack_dir = argv[++i];
        else if (a == "--ngram-path" && i + 1 < argc) cfg.ngram_path = argv[++i];
        else if (a == "--profile" && i + 1 < argc) cfg.profile_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc) cfg.max_ctx = std::atoi(argv[++i]);
        else if (a == "--ngram-cache-mb" && i + 1 < argc) cfg.ngram_cache_mb = static_cast<size_t>(std::atoll(argv[++i]));
        else if (a == "--vram-safety-mb" && i + 1 < argc) cfg.vram_safety_mb = std::atoi(argv[++i]);
        else if (a == "--prefetch" && i + 1 < argc) cfg.prefetch_per_layer = std::atoi(argv[++i]);
        else if (a == "--rebalance" && i + 1 < argc) cfg.rebalance_interval = static_cast<uint64_t>(std::atoll(argv[++i]));
        else if (a == "--no-mtp") cfg.enable_mtp = false;
        else if (a == "--no-cpu-fallback") cfg.cpu_fallback = false;
        else if (a == "--cpu-fallback-frac" && i + 1 < argc) cfg.cpu_fallback_frac_pct = std::atoi(argv[++i]);
        else if (a == "--adapt-min-gain" && i + 1 < argc) cfg.adapt_min_gain = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--adapt-swaps" && i + 1 < argc) cfg.adapt_swaps = std::atoi(argv[++i]);
        else if (a == "--no-adapt-async") cfg.adapt_async = false;
        else if (a == "--promote" && i + 1 < argc) cfg.promote_per_token = std::atoi(argv[++i]);
        else if (a == "--no-graphs") cfg.use_cuda_graphs = false;
        else if (a == "--warm-prefix-file" && i + 1 < argc) warm_prefix_file = argv[++i];
        else if (a == "--prompt-cache-slots" && i + 1 < argc) cfg.prompt_cache_slots = std::atoi(argv[++i]);
        else if (a == "--prompt-cache-file" && i + 1 < argc) prompt_cache_file = argv[++i];
        else if (a == "--expert-ram-slots" && i + 1 < argc) cfg.expert_ram_slots = std::atoi(argv[++i]);
        else if (a == "--prefill-chunk" && i + 1 < argc) cfg.prefill_batch_max = std::atoi(argv[++i]);
        else if (a == "--api-key" && i + 1 < argc) api_key = argv[++i];
        else if (a == "--max-queue" && i + 1 < argc) {
            long long q = std::atoll(argv[++i]);
            max_queue = static_cast<size_t>(q > 0 ? q : 1);
        }
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: agnes-server --model-dir DIR --pack-dir DIR [--host 127.0.0.1] [--port 8080]\n"
                        "                    (or set AGNES_MODEL_DIR and AGNES_PACK_DIR)\n"
                        "                    [--ngram-path FILE] [--max-ctx 8192] [--ngram-cache-mb 512] [--vram-safety-mb 512]\n"
                        "                    [--prefetch 0] [--rebalance 32] [--profile PATH] [--no-mtp]\n"
                        "                    [--cpu-fallback-frac 0] [--no-cpu-fallback]\n"
                        "                    [--adapt-min-gain 0.5] [--adapt-swaps 512] [--rebalance 64] [--no-adapt-async]\n"
                        "                    [--promote 96] [--prompt-cache-slots 3] [--api-key KEY] [--max-queue 8]\n"
                        "                    [--expert-ram-slots N] [--prompt-cache-file FILE] [--prefill-chunk N]\n"
                        "                    Env: AGNES_VISION_MAX_PIXELS (default 147456), AGNES_PROMPT_CACHE_SLOTS, AGNES_API_KEY, AGNES_MAX_QUEUE, AGNES_EXPERT_RAM_SLOTS, AGNES_PROMPT_CACHE_FILE, AGNES_PREFILL_CHUNK\n");
            return 0;
        }
    }

    agnes::AgnesEngine engine;
    std::string err;
    if (!engine.load(cfg, &err)) {
        std::fprintf(stderr, "FATAL: failed to load engine: %s\n", err.c_str());
        return 1;
    }

    if (!warm_prefix_file.empty()) {
        std::ifstream in(warm_prefix_file);
        std::vector<int> ids;
        int id;
        while (in >> id) ids.push_back(id);
        if (ids.empty()) {
            std::fprintf(stderr, "FATAL: empty warm prefix file %s\n", warm_prefix_file.c_str());
            return 1;
        }
        std::printf("Warming prefix cache with %zu tokens...\n", ids.size());
        std::fflush(stdout);
        if (!engine.prewarm_prefix(ids)) {
            std::fprintf(stderr, "FATAL: prewarm_prefix failed\n");
            return 1;
        }
        std::string perr;
        if (!engine.save_prefix_cache(prefix_cache_path(), &perr)) {
            std::fprintf(stderr, "FATAL: saved prefix cache failed: %s\n", perr.c_str());
            return 1;
        }
        std::printf("Saved warm prefix cache: %s\n", prefix_cache_path().c_str());
        engine.shutdown();
        return 0;
    }
    {
        std::string pcache = prefix_cache_path();
        if (access(pcache.c_str(), R_OK) == 0) {
            std::string perr;
            if (engine.load_prefix_cache(pcache, &perr)) {
                std::printf("Loaded warm prefix cache: %s\n", pcache.c_str());
            } else {
                std::printf("Ignoring warm prefix cache: %s\n", perr.c_str());
            }
        }
    }
    if (!prompt_cache_file.empty() && access(prompt_cache_file.c_str(), R_OK) == 0) {
        std::string perr;
        if (engine.load_prompt_cache(prompt_cache_file, &perr)) {
            std::printf("Loaded prompt cache: %s\n", prompt_cache_file.c_str());
        } else {
            std::printf("Ignoring prompt cache: %s\n", perr.c_str());
        }
    }

    agnes::HttpServer server(engine);
    server.set_api_key(api_key);
    server.set_max_queue(max_queue);
    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN); // pipe writes to the image decoder must not kill the server

    if (!server.start(host, port, &err)) {
        std::fprintf(stderr, "FATAL: failed to start HTTP server: %s\n", err.c_str());
        return 1;
    }
    server.wait_until_stopped();
    if (!prompt_cache_file.empty()) {
        std::string perr;
        if (engine.save_prompt_cache(prompt_cache_file, &perr)) {
            std::printf("Saved prompt cache: %s\n", prompt_cache_file.c_str());
        } else {
            std::printf("WARNING: failed to save prompt cache: %s\n", perr.c_str());
        }
    }
    engine.save_profile();
    return 0;
}
