#include "vision.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>
#include <chrono>
#include <unistd.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

extern char** environ;

namespace agnes {

bool VisionEncoder::init(const std::string& vision_bin_path, std::string* err) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    int fd = ::open(vision_bin_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "vision.bin not found: " + vision_bin_path;
        return false;
    }
    PackBlobHeader hdr{};
    if (!SafetensorsIndex::pread_fd(fd, 0, &hdr, sizeof(hdr)) || hdr.magic != kPackMagicDense) {
        ::close(fd);
        if (err) *err = "invalid vision.bin header";
        return false;
    }
    std::vector<PackTensorEntry> vec(hdr.num_entries);
    if (!SafetensorsIndex::pread_fd(fd, sizeof(hdr), vec.data(), vec.size() * sizeof(PackTensorEntry))) {
        ::close(fd);
        if (err) *err = "failed reading vision.bin entries";
        return false;
    }
    ::close(fd);
    entries_.clear();
    for (const auto& e : vec) entries_[e.name] = e;
    path_ = vision_bin_path;
    return true;
}

bool VisionEncoder::ensure_loaded(std::string* err) {
    if (loaded_) return true;
    int fd = ::open(path_.c_str(), O_RDONLY);
    if (fd < 0) { if (err) *err = "cannot open vision.bin"; return false; }
    PackBlobHeader hdr{};
    if (!SafetensorsIndex::pread_fd(fd, 0, &hdr, sizeof(hdr))) { ::close(fd); return false; }
    uint64_t payload = hdr.total_bytes - hdr.data_offset;
    blob_.resize(payload);
    bool ok = SafetensorsIndex::pread_fd(fd, hdr.data_offset, blob_.data(), payload);
    ::close(fd);
    if (!ok) { blob_.clear(); if (err) *err = "failed reading vision.bin payload"; return false; }
    weights_bytes_.store(payload);
    loaded_.store(true);
    return true;
}

void VisionEncoder::unload() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    blob_.clear();
    blob_.shrink_to_fit();
    weights_bytes_.store(0);
    loaded_.store(false);
}

void VisionEncoder::clear_cache() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    image_cache_.clear();
}

const float* VisionEncoder::get_f32(const std::string& name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) return nullptr;
    return reinterpret_cast<const float*>(blob_.data() + it->second.offset);
}

const BlockQ8_0* VisionEncoder::get_q8(const std::string& name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) return nullptr;
    return reinterpret_cast<const BlockQ8_0*>(blob_.data() + it->second.offset);
}

void VisionEncoder::parallel_for_range(int n, const std::function<void(int, int)>& fn) {
    int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    int nt = std::max(1, std::min(n, hw));
    if (nt <= 1) { fn(0, n); return; }
    std::vector<std::thread> ws;
    ws.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        int o0 = (n * t) / nt;
        int o1 = (n * (t + 1)) / nt;
        ws.emplace_back([&, o0, o1]() { fn(o0, o1); });
    }
    for (auto& w : ws) w.join();
}

void VisionEncoder::matmul_q8_f32(const BlockQ8_0* W, const float* x, const float* b, float* y, int seq, int out_d, int in_d) {
    // The packer quantizes each tensor as one flat stream of 32-element blocks, so
    // a row starts on a block boundary only when in_d is a multiple of 32. Vision
    // MLP fc2 has in_d = 4304 (not a multiple of 32); handle that case by indexing
    // blocks from the flat element offset of each row. Full blocks use AVX2/FMA.
    parallel_for_range(out_d, [&](int o0, int o1) {
        for (int o = o0; o < o1; ++o) {
            const size_t base = static_cast<size_t>(o) * in_d;
            const int first_blk = static_cast<int>(base / 32);
            const int last_blk = static_cast<int>((base + in_d - 1) / 32);
            float bias = b ? b[o] : 0.0f;
            // Process 4 tokens per weight pass so each int8 weight block is
            // converted to float once and reused. Same math, about 2x faster.
            for (int s0 = 0; s0 < seq; s0 += 4) {
                const int cnt = std::min(4, seq - s0);
                float acc[4] = {bias, bias, bias, bias};
                for (int blk = first_blk; blk <= last_blk; ++blk) {
                    const size_t bs = static_cast<size_t>(blk) * 32;
                    const int lo = (bs < base) ? static_cast<int>(base - bs) : 0;
                    const int hi = (bs + 32 > base + in_d) ? static_cast<int>(base + in_d - bs) : 32;
                    const BlockQ8_0& wb = W[blk];
                    const float d = fp16_to_f32(wb.d);
                    if (lo == 0 && hi == 32) {
#if defined(__AVX2__)
                        __m256 vacc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                                          _mm256_setzero_ps(), _mm256_setzero_ps()};
                        for (int k = 0; k < 32; k += 8) {
                            __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb.qs + k));
                            __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                            for (int t = 0; t < cnt; ++t) {
                                const float* xb = x + static_cast<size_t>(s0 + t) * in_d + (bs - base) + k;
                                vacc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(xb), vacc[t]);
                            }
                        }
                        for (int t = 0; t < cnt; ++t) {
                            __m128 lo4 = _mm256_castps256_ps128(vacc[t]);
                            __m128 hi4 = _mm256_extractf128_ps(vacc[t], 1);
                            __m128 s4 = _mm_add_ps(lo4, hi4);
                            s4 = _mm_hadd_ps(s4, s4);
                            s4 = _mm_hadd_ps(s4, s4);
                            acc[t] += d * _mm_cvtss_f32(s4);
                        }
#else
                        for (int t = 0; t < cnt; ++t) {
                            const float* xb = x + static_cast<size_t>(s0 + t) * in_d + (bs - base);
                            float bsum = 0.0f;
                            for (int k = 0; k < 32; ++k) bsum += wb.qs[k] * xb[k];
                            acc[t] += d * bsum;
                        }
#endif
                    } else {
                        for (int t = 0; t < cnt; ++t) {
                            const float* xb = x + static_cast<size_t>(s0 + t) * in_d + (bs + lo - base);
                            float bsum = 0.0f;
                            for (int k = lo; k < hi; ++k) bsum += wb.qs[k] * xb[k - lo];
                            acc[t] += d * bsum;
                        }
                    }
                }
                for (int t = 0; t < cnt; ++t) y[static_cast<size_t>(s0 + t) * out_d + o] = acc[t];
            }
        }
    });
}

static inline float dot_f32(const float* a, const float* b, int n) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; k < n; ++k) sum += a[k] * b[k];
    return sum;
#else
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += a[k] * b[k];
    return sum;
#endif
}

void VisionEncoder::layernorm(const float* x, const float* w, const float* b, float* y, int seq, int d, float eps) {
    for (int s = 0; s < seq; ++s) {
        const float* xs = x + s * d;
        float* ys = y + s * d;
        float mean = 0.0f;
        for (int i = 0; i < d; ++i) mean += xs[i];
        mean /= static_cast<float>(d);
        float var = 0.0f;
        for (int i = 0; i < d; ++i) { float v = xs[i] - mean; var += v * v; }
        float inv = 1.0f / std::sqrt(var / static_cast<float>(d) + eps);
        for (int i = 0; i < d; ++i) ys[i] = (xs[i] - mean) * inv * w[i] + b[i];
    }
}

// Decode + resize an image with an in-process pipe to python3/PIL. No shell and
// no temp files: the base64 image goes to stdin and the raw RGB result comes back
// on stdout as [int32 gh][int32 gw][RGB bytes].
static bool run_python_decode(const std::string& b64, std::vector<uint8_t>& out, std::string* err) {
    // Match the model preprocessor: factor = patch_size * merge_size = 16 * 2 = 32.
    // min_pixels follows preprocessor_config.json (65536). max_pixels is capped
    // below the model limit so the CPU vision pass stays fast enough to use.
    static const char* kScript =
        "import base64, io, math, os, struct, sys\n"
        "from PIL import Image\n"
        "raw = base64.b64decode(sys.stdin.buffer.read())\n"
        "im = Image.open(io.BytesIO(raw)).convert('RGB')\n"
        "w, h = im.size\n"
        "factor = 32\n"
        "min_p = 65536\n"
        "max_p = int(os.environ.get('AGNES_VISION_MAX_PIXELS', '147456'))\n"
        "if max_p < min_p: max_p = min_p\n"
        "hb = max(factor, int(round(h / factor)) * factor)\n"
        "wb = max(factor, int(round(w / factor)) * factor)\n"
        "if hb * wb > max_p:\n"
        "    beta = math.sqrt((h * w) / max_p)\n"
        "    hb = max(factor, int(math.floor(h / beta / factor)) * factor)\n"
        "    wb = max(factor, int(math.floor(w / beta / factor)) * factor)\n"
        "elif hb * wb < min_p:\n"
        "    beta = math.sqrt(min_p / (h * w))\n"
        "    hb = max(factor, int(math.ceil(h * beta / factor)) * factor)\n"
        "    wb = max(factor, int(math.ceil(w * beta / factor)) * factor)\n"
        "im = im.resize((wb, hb), Image.BICUBIC)\n"
        "sys.stdout.buffer.write(struct.pack('<ii', hb // 16, wb // 16))\n"
        "sys.stdout.buffer.write(im.tobytes())\n";
    int in_p[2] = {-1, -1};
    int out_p[2] = {-1, -1};
    if (::pipe(in_p) != 0) { if (err) *err = "pipe() failed"; return false; }
    if (::pipe(out_p) != 0) {
        ::close(in_p[0]); ::close(in_p[1]);
        if (err) *err = "pipe() failed";
        return false;
    }
    // Use posix_spawn (vfork on glibc) instead of fork(). The engine pins a large
    // host expert cache (~17 GiB); fork() copies its page tables/pages and can
    // push the machine into OOM, while posix_spawn does not duplicate the VM.
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in_p[0], STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&fa, out_p[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, in_p[0]);
    posix_spawn_file_actions_addclose(&fa, in_p[1]);
    posix_spawn_file_actions_addclose(&fa, out_p[0]);
    posix_spawn_file_actions_addclose(&fa, out_p[1]);
    char* argv[] = {
        const_cast<char*>("python3"),
        const_cast<char*>("-c"),
        const_cast<char*>(kScript),
        static_cast<char*>(nullptr),
    };
    pid_t pid = 0;
    int spawn_rc = ::posix_spawnp(&pid, "python3", &fa, nullptr, argv, environ);
    ::posix_spawn_file_actions_destroy(&fa);
    if (spawn_rc != 0) {
        ::close(in_p[0]); ::close(in_p[1]); ::close(out_p[0]); ::close(out_p[1]);
        if (err) *err = "failed to start python3 (needed for image input): " + std::string(std::strerror(spawn_rc));
        return false;
    }
    ::close(in_p[0]);
    ::close(out_p[1]);
    size_t done = 0;
    while (done < b64.size()) {
        ssize_t w = ::write(in_p[1], b64.data() + done, b64.size() - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            break; // child closed stdin early
        }
        done += static_cast<size_t>(w);
    }
    ::close(in_p[1]);
    out.clear();
    constexpr size_t kMaxDecodedBytes = 64ULL << 20;
    uint8_t buf[65536];
    for (;;) {
        ssize_t r = ::read(out_p[0], buf, sizeof(buf));
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        if (out.size() + static_cast<size_t>(r) > kMaxDecodedBytes) {
            ::close(out_p[0]);
            int st = 0;
            while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
            if (err) *err = "decoded image exceeded maximum allowed size";
            return false;
        }
        out.insert(out.end(), buf, buf + r);
    }
    ::close(out_p[0]);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (err) *err = "image decode failed via PIL";
        return false;
    }
    return true;
}

bool VisionEncoder::decode_image_rgb(const std::string& data_uri, std::vector<uint8_t>& rgb,
                                     int& gh, int& gw, std::string* err) {
    std::string b64 = data_uri;
    size_t comma = data_uri.find(',');
    if (data_uri.rfind("data:", 0) == 0 && comma != std::string::npos) {
        b64 = data_uri.substr(comma + 1);
    }

    std::vector<uint8_t> decoded;
    if (!run_python_decode(b64, decoded, err)) return false;
    if (decoded.size() < 8) { if (err) *err = "truncated image header"; return false; }
    int32_t dims[2] = {0, 0};
    std::memcpy(dims, decoded.data(), 8);
    gh = dims[0]; gw = dims[1];
    if (gh <= 0 || gw <= 0 || (gh % 2) != 0 || (gw % 2) != 0 ||
        static_cast<int64_t>(gh) * gw > 16384) {
        if (err) *err = "bad decoded image dimensions";
        return false;
    }
    int H = gh * 16, W = gw * 16;
    size_t need = static_cast<size_t>(H) * W * 3;
    if (decoded.size() != 8 + need) { if (err) *err = "truncated RGB pixels"; return false; }
    rgb.assign(decoded.begin() + 8, decoded.end());
    return true;
}

void VisionEncoder::preprocess_rgb(const std::vector<uint8_t>& rgb, int gh, int gw, std::vector<float>& patches) {
    const int W = gw * 16;
    // Reorder into spatial-merge block order (2x2 patches grouped together) matching AgnesMoeVisionPatchMerger
    // Patch vector layout: [C=3, T=2 (duplicated single frame), pH=16, pW=16] = 1536 floats per patch
    int np = gh * gw;
    patches.assign(static_cast<size_t>(np) * 3 * 2 * 16 * 16, 0.0f);
    int idx = 0;
    for (int by = 0; by < gh; by += 2) {
        for (int bx = 0; bx < gw; bx += 2) {
            for (int my = 0; my < 2; ++my) {
                for (int mx = 0; mx < 2; ++mx) {
                    int py = by + my, px = bx + mx;
                    float* dst = patches.data() + static_cast<size_t>(idx++) * 1536;
                    for (int c = 0; c < 3; ++c) {
                        for (int dy = 0; dy < 16; ++dy) {
                            for (int dx = 0; dx < 16; ++dx) {
                                int y = py * 16 + dy, x = px * 16 + dx;
                                float val = (rgb[(y * W + x) * 3 + c] / 255.0f - 0.5f) / 0.5f;
                                // temporal slot 0 and 1 identical for still image
                                dst[(c * 2 + 0) * 256 + dy * 16 + dx] = val;
                                dst[(c * 2 + 1) * 256 + dy * 16 + dx] = val;
                            }
                        }
                    }
                }
            }
        }
    }
}

static uint64_t hash_bytes(const void* data, size_t n, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

bool VisionEncoder::encode_data_uri(const std::string& data_uri, VisionResult& out, std::string* err) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    auto tick = [&]() { return cache_tick_++; };
    // Fast path: same data URI string as a cached image.
    for (auto& ce : image_cache_) {
        if (ce.uri == data_uri) {
            out = ce.result;
            ce.stamp = tick();
            image_cache_hits_.fetch_add(1);
            return true;
        }
    }
    auto t_start = std::chrono::steady_clock::now();
    std::vector<uint8_t> rgb;
    int gh = 0, gw = 0;
    if (!decode_image_rgb(data_uri, rgb, gh, gw, err)) return false;
    // Second path: same decoded pixels (e.g. the picture was re-encoded or resized).
    uint64_t ph = hash_bytes(rgb.data(), rgb.size(), 1469598103934665603ULL ^ (static_cast<uint64_t>(gh) << 32) ^ static_cast<uint64_t>(gw));
    for (auto& ce : image_cache_) {
        if (ce.pixel_hash == ph && ce.result.grid_h == gh && ce.result.grid_w == gw) {
            out = ce.result;
            ce.uri = data_uri;
            ce.stamp = tick();
            image_cache_hits_.fetch_add(1);
            return true;
        }
    }
    if (!ensure_loaded(err)) return false;
    std::vector<float> patches;
    preprocess_rgb(rgb, gh, gw, patches);
    auto record_time = [&]() {
        last_encode_ms_.store(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count());
        images_encoded_.fetch_add(1);
    };
    if (gh <= 0 || gw <= 0 || patches.empty()) { record_time(); return false; }
    const int np = gh * gw;
    const int d = kVisHidden;      // 1152
    const int inter = kVisIntermediate; // 4304
    const int nh = kVisNumHeads;   // 16
    const int hd = kVisHeadDim;    // 72

    // 1. PatchEmbed Conv3d (flattened matmul [d, 1536] x [1536])
    const float* pe_w = get_f32("model.visual.patch_embed.proj.weight");
    const float* pe_b = get_f32("model.visual.patch_embed.proj.bias");
    std::vector<float> h(static_cast<size_t>(np) * d, 0.0f);
    parallel_for_range(np, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const float* xp = patches.data() + static_cast<size_t>(p) * 1536;
            for (int o = 0; o < d; ++o) {
                const float* wo = pe_w + static_cast<size_t>(o) * 1536;
                h[static_cast<size_t>(p) * d + o] = pe_b[o] + dot_f32(wo, xp, 1536);
            }
        }
    });


    // 2. Bilinearly interpolate 48x48 pos_embed to (gh, gw) in merge-block order
    const float* pos_emb = get_f32("model.visual.pos_embed.weight"); // [48*48, 1152]
    const int side = 48;
    int pidx = 0;
    for (int by = 0; by < gh; by += 2) {
        for (int bx = 0; bx < gw; bx += 2) {
            for (int my = 0; my < 2; ++my) {
                for (int mx = 0; mx < 2; ++mx) {
                    int py = by + my, px = bx + mx;
                    float fy = (gh > 1) ? static_cast<float>(py) * (side - 1) / (gh - 1) : 0.0f;
                    float fx = (gw > 1) ? static_cast<float>(px) * (side - 1) / (gw - 1) : 0.0f;
                    int y0 = std::min(side - 1, static_cast<int>(fy)), y1 = std::min(side - 1, y0 + 1);
                    int x0 = std::min(side - 1, static_cast<int>(fx)), x1 = std::min(side - 1, x0 + 1);
                    float wy = fy - y0, wx = fx - x0;
                    float* hp = h.data() + static_cast<size_t>(pidx++) * d;
                    for (int k = 0; k < d; ++k) {
                        float v = pos_emb[(y0 * side + x0) * d + k] * (1 - wy) * (1 - wx)
                                + pos_emb[(y0 * side + x1) * d + k] * (1 - wy) * wx
                                + pos_emb[(y1 * side + x0) * d + k] * wy * (1 - wx)
                                + pos_emb[(y1 * side + x1) * d + k] * wy * wx;
                        hp[k] += v;
                    }
                }
            }
        }
    }

    // Precompute axial 2D RoPE cos/sin for each patch
    std::vector<int> pos_y(np), pos_x(np);
    pidx = 0;
    for (int by = 0; by < gh; by += 2) {
        for (int bx = 0; bx < gw; bx += 2) {
            for (int my = 0; my < 2; ++my) {
                for (int mx = 0; mx < 2; ++mx) {
                    pos_y[pidx] = by + my;
                    pos_x[pidx] = bx + mx;
                    pidx++;
                }
            }
        }
    }
    const int sp_dim = hd / 2; // 36
    std::vector<float> inv_freq(sp_dim / 2);
    for (int i = 0; i < sp_dim / 2; ++i) {
        inv_freq[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(sp_dim));
    }
    // RoPE angles do not depend on the layer: precompute cos/sin once per patch.
    std::vector<float> rope_cos(static_cast<size_t>(np) * sp_dim), rope_sin(static_cast<size_t>(np) * sp_dim);
    for (int p = 0; p < np; ++p) {
        for (int i = 0; i < sp_dim; ++i) {
            int pos = (i < sp_dim / 2) ? pos_y[p] : pos_x[p];
            int fi = (i < sp_dim / 2) ? i : (i - sp_dim / 2);
            float ang = static_cast<float>(pos) * inv_freq[fi];
            rope_cos[static_cast<size_t>(p) * sp_dim + i] = std::cos(ang);
            rope_sin[static_cast<size_t>(p) * sp_dim + i] = std::sin(ang);
        }
    }


    // 3. Run 27 ViT blocks
    std::vector<float> xn(np * d), qkv(np * 3 * d), attn_o(np * d), proj_o(np * d);
    std::vector<float> fc1(np * inter), fc2(np * d);
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    for (int l = 0; l < kVisDepth; ++l) {
        std::string pfx = "model.visual.blocks." + std::to_string(l) + ".";
        layernorm(h.data(), get_f32(pfx + "norm1.weight"), get_f32(pfx + "norm1.bias"), xn.data(), np, d);
        matmul_q8_f32(get_q8(pfx + "attn.qkv.weight"), xn.data(), get_f32(pfx + "attn.qkv.bias"), qkv.data(), np, 3 * d, d);

        // Apply axial 2D RoPE to Q and K
        for (int p = 0; p < np; ++p) {
            for (int hh = 0; hh < nh; ++hh) {
                for (int qk = 0; qk < 2; ++qk) {
                    float* v = qkv.data() + (p * 3 + qk) * d + hh * hd;
                    const float* rc = rope_cos.data() + static_cast<size_t>(p) * sp_dim;
                    const float* rs = rope_sin.data() + static_cast<size_t>(p) * sp_dim;
                    for (int i = 0; i < hd / 2; ++i) {
                        float c = rc[i], s = rs[i];
                        float x0 = v[i], x1 = v[i + hd / 2];
                        v[i] = x0 * c - x1 * s;
                        v[i + hd / 2] = x1 * c + x0 * s;
                    }
                }
            }
        }

        // Bidirectional self-attention, parallel across heads (each head writes
        // its own slice of attn_o, so no locking is needed).
        auto run_head = [&](int hh) {
            std::vector<float> scores(static_cast<size_t>(np));
            for (int qi = 0; qi < np; ++qi) {
                const float* qp = qkv.data() + (qi * 3 + 0) * d + hh * hd;
                float mx = -1e30f;
                for (int ki = 0; ki < np; ++ki) {
                    const float* kp = qkv.data() + (ki * 3 + 1) * d + hh * hd;
                    float dot = dot_f32(qp, kp, hd);
                    scores[static_cast<size_t>(ki)] = dot * scale;
                    if (scores[static_cast<size_t>(ki)] > mx) mx = scores[static_cast<size_t>(ki)];
                }
                float sum = 0.0f;
                for (int ki = 0; ki < np; ++ki) {
                    float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
                    scores[static_cast<size_t>(ki)] = e;
                    sum += e;
                }
                float invs = 1.0f / sum;
                float* op = attn_o.data() + qi * d + hh * hd;
                for (int k = 0; k < hd; ++k) op[k] = 0.0f;
                for (int ki = 0; ki < np; ++ki) {
                    float w = scores[static_cast<size_t>(ki)] * invs;
                    const float* vp = qkv.data() + (ki * 3 + 2) * d + hh * hd;
                    for (int k = 0; k < hd; ++k) op[k] += w * vp[k];
                }
            }
        };
        int nt = std::max(1, std::min(nh, std::max(1, static_cast<int>(std::thread::hardware_concurrency()))));
        if (nt == 1) {
            for (int hh = 0; hh < nh; ++hh) run_head(hh);
        } else {
            std::vector<std::thread> hws;
            hws.reserve(static_cast<size_t>(nt));
            for (int t = 0; t < nt; ++t) {
                hws.emplace_back([&, t]() {
                    for (int hh = t; hh < nh; hh += nt) run_head(hh);
                });
            }
            for (auto& th : hws) th.join();
        }
        matmul_q8_f32(get_q8(pfx + "attn.proj.weight"), attn_o.data(), get_f32(pfx + "attn.proj.bias"), proj_o.data(), np, d, d);
        for (int i = 0; i < np * d; ++i) h[i] += proj_o[i];

        // MLP with gelu_pytorch_tanh
        layernorm(h.data(), get_f32(pfx + "norm2.weight"), get_f32(pfx + "norm2.bias"), xn.data(), np, d);
        matmul_q8_f32(get_q8(pfx + "mlp.linear_fc1.weight"), xn.data(), get_f32(pfx + "mlp.linear_fc1.bias"), fc1.data(), np, inter, d);
        parallel_for_range(np, [&](int p0, int p1) {
            for (int p = p0; p < p1; ++p) {
                float* v = fc1.data() + static_cast<size_t>(p) * inter;
                for (int k = 0; k < inter; ++k) {
                    float x = v[k];
                    float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
                    v[k] = 0.5f * x * (1.0f + std::tanh(inner));
                }
            }
        });
        matmul_q8_f32(get_q8(pfx + "mlp.linear_fc2.weight"), fc1.data(), get_f32(pfx + "mlp.linear_fc2.bias"), fc2.data(), np, d, inter);
        for (int i = 0; i < np * d; ++i) h[i] += fc2[i];
    }

    // 4. PatchMerger: LayerNorm (pre-merge dim=1152) -> reshape [nm, 4608] -> fc1 -> GELU -> fc2 [2048]
    const int nm = np / 4;
    const int md = d * 4; // 4608
    layernorm(h.data(), get_f32("model.visual.merger.norm.weight"), get_f32("model.visual.merger.norm.bias"), xn.data(), np, d);
    std::vector<float> m1(nm * md);
    matmul_q8_f32(get_q8("model.visual.merger.linear_fc1.weight"), xn.data(), get_f32("model.visual.merger.linear_fc1.bias"), m1.data(), nm, md, md);
    for (float& v : m1) v = 0.5f * v * (1.0f + std::erf(v * 0.70710678f));

    out.grid_t = 1;
    out.grid_h = gh;
    out.grid_w = gw;
    out.num_merged_tokens = nm;
    out.embeddings.resize(static_cast<size_t>(nm) * kVisOutHidden);
    matmul_q8_f32(get_q8("model.visual.merger.linear_fc2.weight"), m1.data(), get_f32("model.visual.merger.linear_fc2.bias"), out.embeddings.data(), nm, kVisOutHidden, md);

    // Keep the weights loaded for the next image (no 488 MB disk read per request).
    // Store the result in the LRU cache so a chat history that repeats the same
    // image does not pay for the encoder again.
    record_time();
    ImageCacheEntry ce;
    ce.uri = data_uri;
    ce.pixel_hash = ph;
    ce.result = out;
    ce.stamp = tick();
    if (image_cache_.size() >= kImageCacheMax) {
        auto oldest = std::min_element(image_cache_.begin(), image_cache_.end(),
                                      [](const ImageCacheEntry& a, const ImageCacheEntry& b) { return a.stamp < b.stamp; });
        *oldest = std::move(ce);
    } else {
        image_cache_.push_back(std::move(ce));
    }
    return true;
}

} // namespace agnes
