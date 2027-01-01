#include "chat_encoder.hpp"
#include "common.hpp"
#include "mtp_gate.hpp"
#include "ngram_store.hpp"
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

int main() {
    std::printf("=== Agnes-3.1-Flash Engine Unit Tests ===\n");
    test_layer_mapping();
    test_quant_quality();
    test_residency_and_mtp();
    test_tokenizer_and_encoder();
    std::printf("All tests passed!\n");
    return 0;
}
