#include "common.hpp"
#include "pack_format.hpp"
#include "quant.hpp"
#include "safetensors.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace agnes;

static uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1) & ~(a - 1);
}

static void write_all(FILE* f, const void* buf, size_t n) {
    if (n == 0) return;
    if (std::fwrite(buf, 1, n, f) != n) {
        std::fprintf(stderr, "ERROR: short write (%zu bytes)\n", n);
        std::exit(1);
    }
}

static bool should_keep_f32(const std::string& name) {
    return name.find("norm") != std::string::npos ||
           name.find("bias") != std::string::npos ||
           name.find("A_log") != std::string::npos ||
           name.find("conv1d") != std::string::npos ||
           name.find("mlp.gate.weight") != std::string::npos ||
           name.find("shared_expert_gate") != std::string::npos ||
           name.find("block_inject_weight") != std::string::npos ||
           name.find("in_proj_a") != std::string::npos ||
           name.find("in_proj_b") != std::string::npos ||
           name.find("patch_embed") != std::string::npos ||
           name.find("pos_embed") != std::string::npos;
}

static void convert_tensor(
    const SafetensorsIndex& idx,
    const std::string& src_name,
    PackDtype target_dtype,
    std::vector<uint8_t>& out_bytes,
    double& rmse_sum,
    int& rmse_cnt) {
    auto it = idx.tensors.find(src_name);
    if (it == idx.tensors.end()) {
        std::fprintf(stderr, "ERROR: missing tensor %s\n", src_name.c_str());
        std::exit(1);
    }
    std::vector<uint8_t> raw;
    if (!idx.read_tensor_bytes(src_name, raw)) {
        std::fprintf(stderr, "ERROR: failed reading %s\n", src_name.c_str());
        std::exit(1);
    }
    const auto& info = it->second;
    if (target_dtype == PackDtype::I64) {
        out_bytes = std::move(raw);
        return;
    }
    if (info.dtype != "BF16") {
        std::fprintf(stderr, "ERROR: unexpected dtype %s for %s\n", info.dtype.c_str(), src_name.c_str());
        std::exit(1);
    }
    size_t n_elems = raw.size() / 2;
    const uint16_t* bf = reinterpret_cast<const uint16_t*>(raw.data());

    if (target_dtype == PackDtype::F32) {
        out_bytes.resize(n_elems * 4);
        float* dst = reinterpret_cast<float*>(out_bytes.data());
        for (size_t i = 0; i < n_elems; ++i) dst[i] = bf16_to_f32(bf[i]);
    } else if (target_dtype == PackDtype::F16) {
        out_bytes.resize(n_elems * 2);
        uint16_t* dst = reinterpret_cast<uint16_t*>(out_bytes.data());
        for (size_t i = 0; i < n_elems; ++i) dst[i] = f32_to_fp16(bf16_to_f32(bf[i]));
    } else if (target_dtype == PackDtype::Q8_0) {
        if (n_elems % 32 != 0) {
            std::fprintf(stderr, "ERROR: Q8_0 requires multiple of 32 elems: %s (%zu)\n", src_name.c_str(), n_elems);
            std::exit(1);
        }
        size_t nb = n_elems / 32;
        out_bytes.resize(nb * sizeof(BlockQ8_0));
        BlockQ8_0* dst = reinterpret_cast<BlockQ8_0*>(out_bytes.data());
        double sq_err = 0.0, sq_ref = 0.0;
        for (size_t b = 0; b < nb; ++b) {
            quantize_bf16_to_q8_0(bf + b * 32, dst[b]);
            if (b < 256) {
                float d = fp16_to_f32(dst[b].d);
                for (int i = 0; i < 32; ++i) {
                    float ref = bf16_to_f32(bf[b * 32 + i]);
                    float rec = dst[b].qs[i] * d;
                    double diff = ref - rec;
                    sq_err += diff * diff;
                    sq_ref += static_cast<double>(ref) * ref;
                }
            }
        }
        if (sq_ref > 0.0) {
            rmse_sum += std::sqrt(sq_err / sq_ref);
            rmse_cnt++;
        }
    }
}

static void pack_blob(
    const SafetensorsIndex& idx,
    const std::string& out_path,
    const std::vector<std::pair<std::string, std::string>>& items) {
    std::printf("Packing %s (%zu tensors)...\n", out_path.c_str(), items.size());
    std::vector<PackTensorEntry> entries(items.size());
    std::vector<std::vector<uint8_t>> payloads(items.size());
    double rmse_sum = 0.0;
    int rmse_cnt = 0;
    std::mutex mu;
    std::atomic<size_t> next{0};
    int nthreads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));

    std::vector<std::thread> workers;
    for (int t = 0; t < nthreads; ++t) {
        workers.emplace_back([&]() {
            double local_sum = 0.0;
            int local_cnt = 0;
            for (;;) {
                size_t i = next.fetch_add(1);
                if (i >= items.size()) break;
                const auto& [dst_name, src_name] = items[i];
                const auto& info = idx.tensors.at(src_name);
                PackDtype dt = PackDtype::Q8_0;
                if (info.dtype == "I64") dt = PackDtype::I64;
                else if (should_keep_f32(src_name)) dt = PackDtype::F32;

                std::vector<uint8_t> data;
                convert_tensor(idx, src_name, dt, data, local_sum, local_cnt);

                PackTensorEntry e{};
                std::strncpy(e.name, dst_name.c_str(), sizeof(e.name) - 1);
                e.nbytes = data.size();
                e.dtype = static_cast<uint32_t>(dt);
                e.ndim = static_cast<uint32_t>(std::min<size_t>(info.shape.size(), 4));
                for (uint32_t d = 0; d < e.ndim; ++d) e.shape[d] = info.shape[d];
                entries[i] = e;
                payloads[i] = std::move(data);
            }
            std::lock_guard<std::mutex> lk(mu);
            rmse_sum += local_sum;
            rmse_cnt += local_cnt;
        });
    }
    for (auto& w : workers) w.join();

    uint64_t data_offset = align_up(sizeof(PackBlobHeader) + entries.size() * sizeof(PackTensorEntry), 4096);
    uint64_t cur = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        cur = align_up(cur, 256);
        entries[i].offset = cur;
        cur += entries[i].nbytes;
    }

    PackBlobHeader hdr{};
    hdr.magic = kPackMagicDense;
    hdr.version = 1;
    hdr.num_entries = static_cast<uint32_t>(entries.size());
    hdr.data_offset = data_offset;
    hdr.total_bytes = data_offset + cur;

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "ERROR: cannot open %s\n", out_path.c_str()); std::exit(1); }
    write_all(f, &hdr, sizeof(hdr));
    write_all(f, entries.data(), entries.size() * sizeof(PackTensorEntry));
    uint64_t pos = sizeof(hdr) + entries.size() * sizeof(PackTensorEntry);
    if (pos < data_offset) {
        std::vector<uint8_t> pad(data_offset - pos, 0);
        write_all(f, pad.data(), pad.size());
    }
    for (size_t i = 0; i < entries.size(); ++i) {
        uint64_t target = data_offset + entries[i].offset;
        uint64_t fpos = static_cast<uint64_t>(std::ftell(f));
        if (fpos < target) {
            std::vector<uint8_t> pad(target - fpos, 0);
            write_all(f, pad.data(), pad.size());
        }
        write_all(f, payloads[i].data(), payloads[i].size());
    }
    std::fclose(f);
    double avg_nrmse = rmse_cnt > 0 ? (rmse_sum / rmse_cnt) * 100.0 : 0.0;
    std::printf("  -> Wrote %.2f MiB (Q8_0 avg rel-RMSE: %.3f%% across %d matrices)\n",
                hdr.total_bytes / (1024.0 * 1024.0), avg_nrmse, rmse_cnt);
}

static void pack_experts(const SafetensorsIndex& idx, const std::string& out_path, int nthreads) {
    std::printf("Packing %s (41 slots x 256 experts, Q4_G32 MSE-calibrated, %d threads)...\n",
                out_path.c_str(), nthreads);
    uint64_t t0 = now_us();

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "ERROR: cannot open %s\n", out_path.c_str()); std::exit(1); }

    ExpertBlobHeader hdr{};
    hdr.magic = kPackMagicExperts;
    hdr.version = 1;
    hdr.num_slots = kTotalExpertSlots;
    hdr.experts_per_slot = kNumExperts;
    hdr.quant_type = static_cast<uint32_t>(PackDtype::Q4_G32);
    hdr.gate_up_bytes = kQ4GateUpBytes;
    hdr.down_bytes = kQ4DownBytes;
    hdr.expert_stride = kQ4ExpertBytes;
    hdr.data_offset = 4096;

    write_all(f, &hdr, sizeof(hdr));
    std::vector<uint8_t> pad(4096 - sizeof(hdr), 0);
    write_all(f, pad.data(), pad.size());

    // Buffer for one slot (256 experts * 1.6875 MiB = 432 MiB)
    std::vector<uint8_t> slot_buf(static_cast<size_t>(kNumExperts) * kQ4ExpertBytes);
    std::vector<uint8_t> gu_raw, dn_raw;
    double global_sq_err = 0.0, global_sq_ref = 0.0;

    for (int slot = 0; slot < kTotalExpertSlots; ++slot) {
        std::string gu_key, dn_key;
        if (slot < kNumPhysicalLayers) {
            int cl = physical_to_ckpt_layer(slot);
            gu_key = "model.language_model.layers." + std::to_string(cl) + ".mlp.experts.gate_up_proj";
            dn_key = "model.language_model.layers." + std::to_string(cl) + ".mlp.experts.down_proj";
        } else {
            gu_key = "mtp.layers.0.mlp.experts.gate_up_proj";
            dn_key = "mtp.layers.0.mlp.experts.down_proj";
        }

        if (!idx.read_tensor_bytes(gu_key, gu_raw) || !idx.read_tensor_bytes(dn_key, dn_raw)) {
            std::fprintf(stderr, "ERROR: failed reading experts for slot %d (%s)\n", slot, gu_key.c_str());
            std::exit(1);
        }

        const uint16_t* gu_bf = reinterpret_cast<const uint16_t*>(gu_raw.data());
        const uint16_t* dn_bf = reinterpret_cast<const uint16_t*>(dn_raw.data());
        constexpr size_t kGuElemsPerExp = static_cast<size_t>(kExpertGateUpRows) * kExpertGateUpCols; // 2,097,152
        constexpr size_t kDnElemsPerExp = static_cast<size_t>(kExpertDownRows)   * kExpertDownCols;   // 1,048,576

        std::atomic<int> next_exp{0};
        std::mutex mu;
        std::vector<std::thread> workers;
        for (int t = 0; t < nthreads; ++t) {
            workers.emplace_back([&]() {
                float ftmp[32];
                double l_err = 0.0, l_ref = 0.0;
                for (;;) {
                    int e = next_exp.fetch_add(1);
                    if (e >= kNumExperts) break;
                    uint8_t* dst = slot_buf.data() + static_cast<size_t>(e) * kQ4ExpertBytes;
                    BlockQ4_G32* gu_dst = reinterpret_cast<BlockQ4_G32*>(dst);
                    BlockQ4_G32* dn_dst = reinterpret_cast<BlockQ4_G32*>(dst + kQ4GateUpBytes);

                    const uint16_t* g_src = gu_bf + static_cast<size_t>(e) * kGuElemsPerExp;
                    for (size_t b = 0; b < kQ4GateUpBlocks; ++b) {
                        for (int k = 0; k < 32; ++k) ftmp[k] = bf16_to_f32(g_src[b * 32 + k]);
                        quantize_block_q4_g32(ftmp, gu_dst[b], true);
                        if (slot == 0 && e < 4 && b < 128) {
                            float d = fp16_to_f32(gu_dst[b].d);
                            for (int k = 0; k < 16; ++k) {
                                uint8_t q = gu_dst[b].qs[k];
                                float r0 = ((int)(q & 0xF) - 8) * d;
                                float r1 = ((int)(q >> 4) - 8) * d;
                                float e0 = ftmp[2 * k] - r0, e1 = ftmp[2 * k + 1] - r1;
                                l_err += e0 * e0 + e1 * e1;
                                l_ref += ftmp[2 * k] * ftmp[2 * k] + ftmp[2 * k + 1] * ftmp[2 * k + 1];
                            }
                        }
                    }

                    const uint16_t* d_src = dn_bf + static_cast<size_t>(e) * kDnElemsPerExp;
                    for (size_t b = 0; b < kQ4DownBlocks; ++b) {
                        for (int k = 0; k < 32; ++k) ftmp[k] = bf16_to_f32(d_src[b * 32 + k]);
                        quantize_block_q4_g32(ftmp, dn_dst[b], true);
                    }
                }
                if (l_ref > 0.0) {
                    std::lock_guard<std::mutex> lk(mu);
                    global_sq_err += l_err;
                    global_sq_ref += l_ref;
                }
            });
        }
        for (auto& w : workers) w.join();

        write_all(f, slot_buf.data(), slot_buf.size());
        double elapsed = (now_us() - t0) * 1e-6;
        std::printf("\r  slot %2d/%d (%.1f%%) - %.1fs elapsed", slot + 1, kTotalExpertSlots,
                    100.0 * (slot + 1) / kTotalExpertSlots, elapsed);
        std::fflush(stdout);
    }
    std::fclose(f);
    double rel_rmse = global_sq_ref > 0.0 ? std::sqrt(global_sq_err / global_sq_ref) * 100.0 : 0.0;
    double total_gb = (4096.0 + static_cast<double>(kTotalExpertSlots) * kNumExperts * kQ4ExpertBytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("\n  -> Wrote %.2f GiB (sample Q4_G32 rel-RMSE: %.2f%%)\n", total_gb, rel_rmse);
}

static void pack_ngram(const SafetensorsIndex& idx, const std::string& out_path, int nthreads) {
    std::printf("Packing %s (128 shards -> 160M x 128 Q8_NG, %d threads)...\n",
                out_path.c_str(), nthreads);
    uint64_t t0 = now_us();

    NgramBlobHeader hdr{};
    hdr.magic = kPackMagicNgram;
    hdr.version = 2;
    hdr.row_dim = kNgramHeadDim;
    hdr.row_bytes = sizeof(RowQ8_NG);
    hdr.num_parts = kNgramSplitParts;
    hdr.total_rows = kNgramTotalRows;
    hdr.data_offset = 4096;

    // Read exact PLE constants from checkpoint
    std::vector<uint8_t> tmp;
    if (idx.read_tensor_bytes("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", tmp)) {
        std::memcpy(hdr.layer_multipliers, tmp.data(), sizeof(hdr.layer_multipliers));
    }
    if (idx.read_tensor_bytes("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", tmp)) {
        std::memcpy(hdr.head_offsets, tmp.data(), sizeof(hdr.head_offsets));
    }
    if (idx.read_tensor_bytes("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", tmp)) {
        std::memcpy(hdr.head_vocab_sizes, tmp.data(), sizeof(hdr.head_vocab_sizes));
    }

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "ERROR: cannot open %s\n", out_path.c_str()); std::exit(1); }
    write_all(f, &hdr, sizeof(hdr));
    std::vector<uint8_t> pad(4096 - sizeof(hdr), 0);
    write_all(f, pad.data(), pad.size());

    std::vector<uint8_t> shard_raw;
    std::vector<RowQ8_NG> shard_out(kNgramShardRows);
    for (int part = 0; part < kNgramSplitParts; ++part) {
        std::string key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                          std::to_string(part) + ".weight";
        if (!idx.read_tensor_bytes(key, shard_raw)) {
            std::fprintf(stderr, "ERROR: failed reading %s\n", key.c_str());
            std::exit(1);
        }
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(shard_raw.data());
        std::vector<std::thread> workers;
        for (int t = 0; t < nthreads; ++t) {
            workers.emplace_back([&, t]() {
                int64_t r0 = (kNgramShardRows * t) / nthreads;
                int64_t r1 = (kNgramShardRows * (t + 1)) / nthreads;
                for (int64_t r = r0; r < r1; ++r) {
                    quantize_bf16_row_q8_ng(bf + r * kNgramHeadDim, shard_out[static_cast<size_t>(r)]);
                }
            });
        }
        for (auto& w : workers) w.join();
        write_all(f, shard_out.data(), shard_out.size() * sizeof(RowQ8_NG));
        if ((part + 1) % 8 == 0 || part == kNgramSplitParts - 1) {
            double elapsed = (now_us() - t0) * 1e-6;
            std::printf("\r  shard %3d/%d (%.1f%%) - %.1fs elapsed", part + 1, kNgramSplitParts,
                        100.0 * (part + 1) / kNgramSplitParts, elapsed);
            std::fflush(stdout);
        }
    }
    std::fclose(f);
    double total_gb = (4096.0 + static_cast<double>(kNgramTotalRows) * sizeof(RowQ8_NG)) / (1024.0 * 1024.0 * 1024.0);
    std::printf("\n  -> Wrote %.2f GiB\n", total_gb);
}

int main(int argc, char** argv) {
    std::string model_dir = std::getenv("AGNES_MODEL_DIR") ? std::getenv("AGNES_MODEL_DIR") : "";
    std::string out_dir = std::getenv("AGNES_PACK_DIR") ? std::getenv("AGNES_PACK_DIR") : "";
    int nthreads = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
    bool force = false;
    bool skip_ngram = false;
    bool skip_experts = false;
    bool only_ngram = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--threads" && i + 1 < argc) nthreads = std::atoi(argv[++i]);
        else if (a == "--force") force = true;
        else if (a == "--skip-ngram") skip_ngram = true;
        else if (a == "--skip-experts") skip_experts = true;
        else if (a == "--only-ngram") only_ngram = true;
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: agnes-pack --model-dir DIR --out-dir DIR [--threads N] [--force]\n"
                        "                  [--skip-ngram] [--skip-experts] [--only-ngram]\n"
                        "       (or set AGNES_MODEL_DIR and AGNES_PACK_DIR)\n");
            return 0;
        }
    }

    if (model_dir.empty() || out_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model-dir and --out-dir are required (or set AGNES_MODEL_DIR and AGNES_PACK_DIR).\n");
        return 2;
    }
    if (!fs::is_directory(model_dir)) {
        std::fprintf(stderr, "ERROR: model directory does not exist: %s\n", model_dir.c_str());
        return 2;
    }
    fs::create_directories(out_dir);
    std::printf("=== Agnes-3.1-Flash Offline Packer ===\n");
    std::printf("  Source : %s\n", model_dir.c_str());
    std::printf("  Output : %s\n", out_dir.c_str());
    std::printf("  Threads: %d\n", nthreads);

    SafetensorsIndex idx;
    std::string err;
    if (!idx.load(model_dir, &err)) {
        std::fprintf(stderr, "ERROR loading index: %s\n", err.c_str());
        return 1;
    }
    std::printf("Indexed %zu tensors across 37 shards.\n", idx.tensors.size());

    // Build lists for dense.bin, mtp_dense.bin, vision.bin
    std::vector<std::pair<std::string, std::string>> dense_items, mtp_items, vis_items;
    for (const auto& kv : idx.tensors) {
        const std::string& k = kv.first;
        if (k.find("ngram_embedding.shard_") != std::string::npos) continue;
        if (k.find(".mlp.experts.") != std::string::npos) continue;

        if (k.rfind("model.visual.", 0) == 0) {
            vis_items.emplace_back(k, k);
        } else if (k.rfind("mtp.", 0) == 0) {
            mtp_items.emplace_back(k, k);
        } else if (k.rfind("model.language_model.layers.", 0) == 0) {
            // Parse layer number; deduplicate layers 20..27!
            const char* p = k.c_str() + std::strlen("model.language_model.layers.");
            int ckpt_l = std::atoi(p);
            if (ckpt_l >= 20 && ckpt_l <= 27) continue; // shared with 16..19!
            int phys_l = (ckpt_l < 20) ? ckpt_l : (ckpt_l - 8);
            const char* dot = std::strchr(p, '.');
            if (!dot) continue;
            std::string dst_name = "layers." + std::to_string(phys_l) + std::string(dot);
            dense_items.emplace_back(dst_name, k);
        } else {
            // embed_tokens, lm_head, hyper_connection_mixer
            dense_items.emplace_back(k, k);
        }
    }

    auto sort_fn = [](const auto& a, const auto& b) { return a.first < b.first; };
    std::sort(dense_items.begin(), dense_items.end(), sort_fn);
    std::sort(mtp_items.begin(), mtp_items.end(), sort_fn);
    std::sort(vis_items.begin(), vis_items.end(), sort_fn);

    if (only_ngram) {
        std::string p_ng = out_dir + "/ngram.bin";
        pack_ngram(idx, p_ng, nthreads);
        std::printf("=== N-gram Packing Complete ===\n");
        return 0;
    }

    std::string p_dense = out_dir + "/dense.bin";
    std::string p_mtp = out_dir + "/mtp_dense.bin";
    std::string p_vis = out_dir + "/vision.bin";
    std::string p_exp = out_dir + "/experts.bin";
    std::string p_ng = out_dir + "/ngram.bin";

    if (force || !fs::exists(p_dense)) pack_blob(idx, p_dense, dense_items);
    else std::printf("Skipping existing %s\n", p_dense.c_str());

    if (force || !fs::exists(p_mtp)) pack_blob(idx, p_mtp, mtp_items);
    else std::printf("Skipping existing %s\n", p_mtp.c_str());

    if (force || !fs::exists(p_vis)) pack_blob(idx, p_vis, vis_items);
    else std::printf("Skipping existing %s\n", p_vis.c_str());

    if (!skip_experts) {
        if (force || !fs::exists(p_exp)) pack_experts(idx, p_exp, nthreads);
        else std::printf("Skipping existing %s\n", p_exp.c_str());
    }

    if (!skip_ngram) {
        if (force || !fs::exists(p_ng)) pack_ngram(idx, p_ng, nthreads);
        else std::printf("Skipping existing %s\n", p_ng.c_str());
    }

    // Save metadata JSON manifest
    JsonValue meta = JsonValue::make_obj();
    meta["model_name"] = JsonValue::make_str("agnes-3.1-flash");
    meta["source_dir"] = JsonValue::make_str(model_dir);
    meta["pack_format"] = JsonValue::make_str("AGNESPAK-v1");
    meta["num_logical_layers"] = JsonValue::make_num(kNumLogicalLayers);
    meta["num_physical_layers"] = JsonValue::make_num(kNumPhysicalLayers);
    meta["deduplicated_layers"] = JsonValue::make_str("16-27 (4 physical slots x 3 passes)");
    meta["dense_quant"] = JsonValue::make_str("Q8_0 (norms/routers/gates/hc_inject in F32)");
    meta["expert_quant"] = JsonValue::make_str("Q4_G32 (4.5 bpw, MSE-calibrated)");
    meta["ngram_quant"] = JsonValue::make_str("Q8_NG (128d per-row FP16 scale + int8, 130B/row)");
    FILE* mf = std::fopen((out_dir + "/manifest.json").c_str(), "w");
    if (mf) {
        std::string s = json_dump(meta) + "\n";
        std::fwrite(s.data(), 1, s.size(), mf);
        std::fclose(mf);
    }

    std::printf("=== Packing Complete ===\n");
    return 0;
}
