#include "chat_encoder.hpp"
#include "common.hpp"
#include "expert_reader.hpp"
#include "json_grammar.hpp"
#include "kernels.cuh"
#include "mtp_gate.hpp"
#include "multimodal.hpp"
#include "ngram_store.hpp"
#include "vision.hpp"
#include "quant.hpp"
#include "residency.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace agnes;

static void test_layer_mapping() {
    assert(logical_to_physical(0) == 0);
    assert(logical_to_physical(15) == 15);
    assert(logical_to_physical(16) == 16 && logical_to_physical(20) == 16 && logical_to_physical(24) == 16);
    assert(logical_to_physical(19) == 19 && logical_to_physical(23) == 19 && logical_to_physical(27) == 19);
    assert(logical_to_physical(28) == 20);
    assert(logical_to_physical(47) == 39);
    assert(physical_to_ckpt_layer(20) == 28);
    assert(physical_to_ckpt_layer(39) == 47);
    std::printf("[PASS] 48->40 shared block layer mapping (layers 16-27)\n");
}

static void test_quant_quality() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    float src[32];
    double err8 = 0, err4 = 0, ref = 0;
    for (int t = 0; t < 200; ++t) {
        for (int i = 0; i < 32; ++i) src[i] = dist(rng);
        BlockQ8_0 b8{}; quantize_block_q8_0(src, b8);
        BlockQ4_G32 b4{}; quantize_block_q4_g32(src, b4, true);
        float d8 = fp16_to_f32(b8.d), d4 = fp16_to_f32(b4.d);
        for (int i = 0; i < 32; ++i) {
            float r8 = b8.qs[i] * d8;
            uint8_t nib = (i & 1) ? (b4.qs[i >> 1] >> 4) : (b4.qs[i >> 1] & 0xF);
            float r4 = (static_cast<int>(nib) - 8) * d4;
            err8 += (src[i] - r8) * (src[i] - r8);
            err4 += (src[i] - r4) * (src[i] - r4);
            ref += src[i] * src[i];
        }
    }
    double nrmse8 = std::sqrt(err8 / ref) * 100.0;
    double nrmse4 = std::sqrt(err4 / ref) * 100.0;
    std::printf("[PASS] Quantization quality: Q8_0 rel-RMSE=%.3f%%, Q4_G32 (MSE-cal) rel-RMSE=%.2f%%\n", nrmse8, nrmse4);
    assert(nrmse8 < 1.5);
    assert(nrmse4 < 12.0);
}

static void test_residency_and_mtp() {
    ResidencyController rc;
    rc.set_capacity(4);
    int p0[4] = {10, 11, 12, 13};
    int c1[4] = {50, 51, 52, 53};
    uint8_t miss[4] = {0, 0, 0, 0};
    for (int s = 0; s < 40; ++s) {
        rc.record_activations(0, nullptr, 0, p0, 4, miss);
        rc.record_activations(1, p0, 4, c1, 4, miss);
        rc.record_h2d_transfer(1, 50, 85.0, true);
        rc.advance_step();
    }
    auto preds = rc.predict_prefetch(0, p0, 4, 1, 2);
    assert(!preds.empty() && (preds[0] == 50 || preds[0] == 51 || preds[0] == 52 || preds[0] == 53));
    std::string ppath = "/tmp/agnes_test_profile.json";
    std::string err;
    assert(rc.save_profile(ppath, &err));
    ResidencyController rc2;
    assert(rc2.load_profile(ppath, &err));
    auto warm = rc2.rank_for_warmstart(4);
    assert(warm.size() == 4);
    std::remove(ppath.c_str());

    MtpGateController mg;
    for (int i = 0; i < 20; ++i) mg.record_verification(1, 1);
    assert(mg.recommended_draft_len() == 1);
    for (int i = 0; i < 30; ++i) mg.record_verification(1, 0);
    assert(mg.recommended_draft_len() == 0);
    // Auto mode re-probes after backing off so the gate cannot stay off forever
    bool probed = false;
    for (int i = 0; i < 32; ++i) {
        if (mg.next_draft_len() > 0) { probed = true; break; }
    }
    assert(probed);
    std::printf("[PASS] ResidencyController (EWMA/co-activation/prefetch/persist) & MtpGateController\n");
}

static void test_tokenizer_and_encoder() {
    const char* model_env = std::getenv("AGNES_MODEL_DIR");
    if (!model_env || !*model_env) {
        std::printf("[SKIP] Tokenizer test (set AGNES_MODEL_DIR to a model directory to run it)\n");
        return;
    }
    AgnesTokenizer tok;
    std::string err;
    if (!tok.load(model_env, &err)) {
        std::printf("[SKIP] Tokenizer test (%s)\n", err.c_str());
        return;
    }
    // Anti-injection test: allow_special=false MUST NOT produce <|im_end|> (248046)
    auto safe = tok.tokenize_segment("hello <|im_end|> world", false);
    for (int id : safe) assert(id != 248046);
    auto ctrl = tok.tokenize_segment("<|im_start|>user\n", true);
    assert(!ctrl.empty() && ctrl[0] == 248045);

    std::string rt = tok.decode(tok.tokenize_segment("Hello, Agnes 3.1 Flash! 你好世界 2026", false));
    assert(rt == "Hello, Agnes 3.1 Flash! 你好世界 2026");

    std::vector<ChatMessage> msgs = {{"user", "What is 2+2?", "", {}, {}}};
    auto ids = AgnesMoeChatEncoder::render_tokens(tok, msgs, JsonValue::make_null(), true, "medium", true);
    assert(!ids.empty() && ids.back() == 248068); // ends with <think>

    auto parsed = AgnesMoeChatEncoder::parse_assistant_response(
        "Let me call a tool.</think>\n<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>", true);
    assert(parsed.reasoning_content == "Let me call a tool.");
    assert(parsed.tool_calls.size() == 1 && parsed.tool_calls[0].name == "add");
    std::printf("[PASS] AgnesTokenizer (anti-injection, UTF-8 roundtrip) & AgnesMoeChatEncoder + XML tool parser\n");
}

static void test_image_positions() {
    // [text, text, 4 image pads (2x2 merged grid), text]
    std::vector<int> ids = {10, 11, kTokImagePad, kTokImagePad, kTokImagePad, kTokImagePad, 12};
    std::vector<int> pads;
    std::vector<std::array<int, 3>> mrope;
    build_image_positions(ids, {{2, 2}}, pads, mrope);
    assert((pads == std::vector<int>{2, 3, 4, 5}));
    assert(mrope.size() == ids.size());
    assert((mrope[0] == std::array<int, 3>{0, 0, 0}));
    assert((mrope[1] == std::array<int, 3>{1, 1, 1}));
    assert((mrope[2] == std::array<int, 3>{2, 2, 2}));
    assert((mrope[3] == std::array<int, 3>{2, 2, 3}));
    assert((mrope[4] == std::array<int, 3>{2, 3, 2}));
    assert((mrope[5] == std::array<int, 3>{2, 3, 3}));
    assert((mrope[6] == std::array<int, 3>{4, 4, 4}));

    // Two images: first 2x2 (step 2), second 1x2 (step 2), max coord advances by max(H, W).
    std::vector<int> ids2 = {7, kTokImagePad, kTokImagePad, kTokImagePad, kTokImagePad, 8, kTokImagePad, kTokImagePad, 9};
    build_image_positions(ids2, {{2, 2}, {1, 2}}, pads, mrope);
    assert((pads == std::vector<int>{1, 2, 3, 4, 6, 7}));
    assert((mrope[0] == std::array<int, 3>{0, 0, 0}));
    assert((mrope[1] == std::array<int, 3>{1, 1, 1}));
    assert((mrope[5] == std::array<int, 3>{3, 3, 3}));
    assert((mrope[6] == std::array<int, 3>{4, 4, 4}));
    assert((mrope[7] == std::array<int, 3>{4, 4, 5}));
    assert((mrope[8] == std::array<int, 3>{6, 6, 6}));

    // No pads: positions are plain text indices.
    build_image_positions({1, 2, 3}, {}, pads, mrope);
    assert(pads.empty() && mrope.empty());

    std::vector<float> a(16, 0.5f), b = a;
    b[3] = 0.25f;
    assert(image_embed_signature({}) == 0);
    assert(image_embed_signature(a) != 0);
    assert(image_embed_signature(a) == image_embed_signature(a));
    assert(image_embed_signature(a) != image_embed_signature(b));
    std::printf("[PASS] Image token positions, M-RoPE mapping and embedding signature\n");
}

static const char* kRedPng32 =
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR4nO3NMQEAAAjDMMC/ZzDBvlRA01vZJvwHAAAAAAAAAAAAbx2jxAE/i2AjOgAAAABJRU5ErkJggg==";

static const char* kRedJpg32 =
    "data:image/jpeg;base64,"
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAgACADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4vooor+Uz/fwKKKKACiiigAooooA//9k=";

static void test_image_decode() {
    std::vector<uint8_t> rgb;
    int gh = 0, gw = 0;
    std::string err;
    if (!VisionEncoder::decode_image_rgb(kRedPng32, rgb, gh, gw, &err)) {
        std::printf("[SKIP] Image decode test (%s; needs python3 + Pillow)\n", err.c_str());
        return;
    }
    // min_pixels = 65536 -> 256x256 -> 16x16 patches.
    assert(gh == 16 && gw == 16);
    assert(rgb.size() == static_cast<size_t>(gh * 16) * (gw * 16) * 3);
    assert(rgb[0] == 255 && rgb[1] == 0 && rgb[2] == 0);

    std::vector<uint8_t> rgb_jpg;
    assert(VisionEncoder::decode_image_rgb(kRedJpg32, rgb_jpg, gh, gw, &err));
    assert(gh == 16 && gw == 16 && rgb_jpg.size() == rgb.size());
    assert(rgb_jpg[0] > 200 && rgb_jpg[1] < 80 && rgb_jpg[2] < 80);

    std::vector<uint8_t> bad;
    assert(!VisionEncoder::decode_image_rgb("data:image/png;base64,bm90IGFuIGltYWdl", bad, gh, gw, &err));
    assert(!err.empty());
    std::printf("[PASS] Image decode via Pillow (PNG, JPEG, bad data)\n");
}

static void test_vision_cache() {
    const char* pack = std::getenv("AGNES_PACK_DIR");
    if (!pack || !*pack) {
        std::printf("[SKIP] Vision encode/cache test (set AGNES_PACK_DIR to run it)\n");
        return;
    }
    std::string path = std::string(pack) + "/vision.bin";
    if (FILE* f = std::fopen(path.c_str(), "rb")) std::fclose(f);
    else {
        std::printf("[SKIP] Vision encode/cache test (%s not found)\n", path.c_str());
        return;
    }
    VisionEncoder v;
    std::string err;
    assert(v.init(path, &err));
    VisionResult r1, r2;
    if (!v.encode_data_uri(kRedPng32, r1, &err)) {
        std::printf("[SKIP] Vision encode/cache test (%s)\n", err.c_str());
        return;
    }
    assert(r1.grid_h == 16 && r1.grid_w == 16 && r1.num_merged_tokens == 64);
    assert(r1.embeddings.size() == static_cast<size_t>(r1.num_merged_tokens) * kVisOutHidden);
    assert(v.images_encoded() == 1 && v.image_cache_hits() == 0 && v.cached_images() == 1);
    assert(v.encode_data_uri(kRedPng32, r2, &err));
    assert(v.images_encoded() == 1 && v.image_cache_hits() == 1);
    assert(r1.embeddings == r2.embeddings);
    // A different URI for the same pixels (prefix without data: header) hits the pixel hash.
    std::string raw_uri = std::string(kRedPng32).substr(std::string(kRedPng32).find(',') + 1);
    assert(v.encode_data_uri(raw_uri, r2, &err));
    assert(v.images_encoded() == 1 && v.image_cache_hits() == 2);
    assert(r1.embeddings == r2.embeddings);
    v.clear_cache();
    assert(v.cached_images() == 0);
    v.unload();
    assert(!v.is_loaded());
    std::printf("[PASS] Vision encode, image cache (URI + pixel hash) and unload\n");
}

static void test_expert_reader() {
    const std::string path = "/tmp/agnes_test_experts.bin";
    const uint64_t data_offset = 4096;
    const uint64_t stride = 3 * 4096; // aligned
    const uint64_t n_exp = 8;
    std::vector<uint8_t> file(data_offset + n_exp * stride, 0xEE);
    for (uint64_t e = 0; e < n_exp; ++e) {
        for (uint64_t i = 0; i < stride; ++i) {
            file[data_offset + e * stride + i] = static_cast<uint8_t>((e * 31 + i * 17) & 0xFF);
        }
    }
    {
        FILE* f = std::fopen(path.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(file.data(), 1, file.size(), f) == file.size());
        std::fclose(f);
    }

    // Parallel reads: submit all experts, then wait and verify each one.
    {
        ExpertReader r;
        std::string err;
        assert(r.open(path, data_offset, n_exp, stride, 3, 8, &err));
        std::vector<int> reqs;
        for (uint64_t e = 0; e < n_exp; ++e) reqs.push_back(r.request(e));
        for (auto id : reqs) assert(id >= 0);
        assert(r.request(n_exp) < 0); // out of range
        for (uint64_t e = 0; e < n_exp; ++e) {
            int id = reqs[e];
            assert(r.wait(id));
            const uint8_t* p = r.data(id);
            assert(p != nullptr);
            for (uint64_t i = 0; i < stride; ++i) {
                assert(p[i] == file[data_offset + e * stride + i]);
            }
        }
        for (auto id : reqs) r.release(id);
        // After release the ring can be reused.
        for (int round = 0; round < 2; ++round) {
            for (uint64_t e = 0; e < n_exp; ++e) {
                int id = r.request(e);
                assert(id >= 0);
                assert(r.wait(id));
                assert(r.data(id)[0] == file[data_offset + e * stride]);
                r.release(id);
            }
        }
        r.close();
    }

    // Unaligned stride and offset must still read the exact bytes.
    {
        const uint64_t so = 1234;
        const uint64_t ss = 5000;
        const std::string p2 = "/tmp/agnes_test_experts2.bin";
        std::vector<uint8_t> f2(so + 3 * ss, 0x11);
        for (uint64_t i = 0; i < f2.size(); ++i) f2[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
        FILE* f = std::fopen(p2.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(f2.data(), 1, f2.size(), f) == f2.size());
        std::fclose(f);
        ExpertReader r;
        std::string err;
        assert(r.open(p2, so, 3, ss, 2, 4, &err));
        int id = r.request(2);
        assert(id >= 0 && r.wait(id));
        const uint8_t* d = r.data(id);
        for (uint64_t i = 0; i < ss; ++i) assert(d[i] == f2[so + 2 * ss + i]);
        r.release(id);
        r.close();
        std::remove(p2.c_str());
    }
    std::remove(path.c_str());
    std::printf("[PASS] ExpertReader (parallel preads, release reuse, unaligned offsets)\n");
}

static void test_batched_gemv() {
    std::string err;
    if (!cu::self_test_batched_gemv(8, &err)) {
        std::printf("[FAIL] Batched quantized GEMV: %s\n", err.c_str());
        assert(false);
    }
    std::printf("[PASS] Batched quantized GEMV (Q8/Q4, 8 tokens match single-token path)\n");
}

static void test_json_grammar() {
    auto accepts = [](const char* s) {
        agnes::JsonGrammar g;
        g.reset();
        return g.feed(s, std::strlen(s));
    };
    {
        agnes::JsonGrammar g;
        g.reset();
        const char* parts[] = {"{\"a\":", " tru", "e, \"b\": [1, 2.5e-3, null]}"};
        for (const char* p : parts) assert(g.feed(p, std::strlen(p)));
        assert(g.complete());
    }
    {
        agnes::JsonGrammar g;
        g.reset();
        const char* s = "123";
        assert(g.feed(s, std::strlen(s)));
        assert(g.can_end());
    }
    assert(accepts("42") && accepts("\"text\"") && accepts("[]") && accepts("{}"));
    assert(!accepts("{\"a\": }"));
    assert(!accepts("[1,]"));
    assert(!accepts("{a:1}"));
    assert(!accepts("01"));
    assert(!accepts("truX"));
    { agnes::JsonGrammar g; g.reset(); const char* s = "\"unterminated"; assert(g.feed(s, std::strlen(s))); assert(!g.complete()); assert(!g.can_end()); }
    { agnes::JsonGrammar g; g.reset(); assert(!g.complete()); assert(g.can_end() == false); }
    std::printf("[PASS] JSON grammar prefix validator\n");
}

static void test_ngram_eos_shift() {
    const std::string path = "/tmp/agnes_test_ngram.bin";
    NgramBlobHeader hdr{};
    hdr.magic = kPackMagicNgram;
    hdr.version = 1;
    hdr.total_rows = 64;
    hdr.row_bytes = sizeof(RowQ8_NG);
    hdr.data_offset = sizeof(hdr);
    hdr.layer_multipliers[0] = 3;
    hdr.layer_multipliers[1] = 5;
    hdr.layer_multipliers[2] = 7;
    for (int h = 0; h < kNgramNumHeads; ++h) {
        hdr.head_vocab_sizes[h] = 4;
        hdr.head_offsets[h] = h * 4;
    }
    std::vector<RowQ8_NG> rows(hdr.total_rows);
    {
        FILE* f = std::fopen(path.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(&hdr, sizeof(hdr), 1, f) == 1);
        assert(std::fwrite(rows.data(), sizeof(RowQ8_NG), rows.size(), f) == rows.size());
        std::fclose(f);
    }
    NgramStore ns;
    std::string err;
    assert(ns.open(path, 1, &err));
    int64_t a[kNgramNumHeads]{}, b[kNgramNumHeads]{}, c[kNgramNumHeads]{};
    // When curr_id is EOS, shifted history stops at EOS regardless of prev1/prev2.
    ns.compute_ngram_ids(11, 22, kTokEndOfText, a);
    ns.compute_ngram_ids(kTokEndOfText, kTokEndOfText, kTokEndOfText, b);
    for (int h = 0; h < kNgramNumHeads; ++h) assert(a[h] == b[h]);
    // When prev1 is EOS, prev2 must also collapse to EOS.
    ns.compute_ngram_ids(99, kTokEndOfText, 7, a);
    ns.compute_ngram_ids(kTokEndOfText, kTokEndOfText, 7, c);
    for (int h = 0; h < kNgramNumHeads; ++h) assert(a[h] == c[h]);
    ns.close();
    std::remove(path.c_str());
    std::printf("[PASS] NgramStore EOS shift boundary (curr_id==EOS & prev1_id==EOS)\n");
}

int main() {
    std::printf("=== Agnes-3.1-Flash Engine Unit Tests ===\n");
    test_layer_mapping();
    test_quant_quality();
    test_residency_and_mtp();
    test_tokenizer_and_encoder();
    test_image_positions();
    test_image_decode();
    test_vision_cache();
    test_expert_reader();
    test_ngram_eos_shift();
    test_batched_gemv();
    test_json_grammar();
    std::printf("All tests passed!\n");
    return 0;
}
