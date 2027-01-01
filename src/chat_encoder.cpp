#include "chat_encoder.hpp"
#include "common.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <regex>

namespace agnes {

// Match Python json.dumps default separators (", " and ": ") for prompt-exact tool blocks.
static void json_dump_py_into(const JsonValue& v, std::string& out) {
    switch (v.type) {
        case JsonValue::Null: out += "null"; break;
        case JsonValue::Bool: out += (v.bool_val ? "true" : "false"); break;
        case JsonValue::Number: {
            if (!std::isfinite(v.num_val)) out += "null";
            else {
                double iv = std::trunc(v.num_val);
                if (iv == v.num_val && std::fabs(v.num_val) < 9e15) out += std::to_string(static_cast<long long>(iv));
                else { char buf[64]; std::snprintf(buf, sizeof(buf), "%.10g", v.num_val); out += buf; }
            }
            break;
        }
        case JsonValue::String: json_escape_into(v.str_val, out); break;
        case JsonValue::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i) out += ", ";
                json_dump_py_into(v.arr_val[i], out);
            }
            out.push_back(']');
            break;
        case JsonValue::Object:
            out.push_back('{');
            bool first = true;
            for (const auto& kv : v.obj_val) {
                if (!first) out += ", ";
                first = false;
                json_escape_into(kv.first, out);
                out += ": ";
                json_dump_py_into(kv.second, out);
            }
            out.push_back('}');
            break;
    }
}

static std::string json_dump_py(const JsonValue& v) {
    std::string out;
    json_dump_py_into(v, out);
    return out;
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string AgnesMoeChatEncoder::normalize_reasoning_effort(
    const std::string& effort, bool has_enable, bool enable_thinking) {
    if (has_enable && !enable_thinking) return "off";
    if (effort == "off" || effort == "none") return "off";
    if (effort == "low") return "low";
    if (effort == "medium") return "medium";
    if (effort == "high") return "high";
    return "xhigh";
}

static std::string reasoning_instruction(const std::string& effort) {
    if (effort == "medium") return "Reasoning effort is set to high."; // matches encoding_agnes_moe.py line 155!
    if (effort == "low" || effort == "high" || effort == "xhigh" || effort == "off") {
        return "Reasoning effort is set to " + effort + ".";
    }
    return "Reasoning effort is set to xhigh.";
}

static void render_tools_block(std::vector<EncodeSegment>& segs, const JsonValue& tools) {
    if (!tools.is_arr() || tools.arr_val.empty()) return;
    segs.push_back({
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n", true, "tools/prose"});
    for (const auto& t : tools.arr_val) {
        JsonValue fn = t;
        if (t.is_obj() && t.has("type") && t.has("function")) {
            fn = t;
        } else if (t.is_obj() && t.has("function")) {
            fn = JsonValue::make_obj();
            fn["type"] = JsonValue::make_str("function");
            fn["function"] = t.at("function");
        } else if (t.is_obj()) {
            fn = JsonValue::make_obj();
            fn["type"] = JsonValue::make_str("function");
            fn["function"] = t;
        }
        segs.push_back({json_dump_py(fn), false, "tools/schema"});
        segs.push_back({"\n", true, "tools/sep"});
    }
    segs.push_back({
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n", true, "tools/prose2"});
    segs.push_back({"<tool_call>\n", true, "tools/ex"});
    segs.push_back({
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n", false, "tools/ex"});
    segs.push_back({"</tool_call>", true, "tools/ex"});
}

static void render_tool_calls(std::vector<EncodeSegment>& segs, const std::vector<JsonValue>& tcs) {
    for (const auto& tc : tcs) {
        JsonValue fn = tc.has("function") ? tc.at("function") : tc;
        std::string name = fn.at("name").get_str();
        JsonValue args_val = fn.at("arguments");
        JsonValue args_obj = JsonValue::make_obj();
        if (args_val.is_str()) {
            json_parse(args_val.str_val, args_obj);
        } else if (args_val.is_obj()) {
            args_obj = args_val;
        }
        std::string body = "<function=" + name + ">\n";
        if (args_obj.is_obj()) {
            for (const auto& kv : args_obj.obj_val) {
                std::string vs = kv.second.is_str() ? kv.second.str_val : json_dump_py(kv.second);
                body += "<parameter=" + kv.first + ">\n" + vs + "\n</parameter>\n";
            }
        }
        body += "</function>\n";
        segs.push_back({"<tool_call>\n", true, "tc/open"});
        segs.push_back({body, false, "tc/body"});
        segs.push_back({"</tool_call>", true, "tc/close"});
    }
}

std::vector<EncodeSegment> AgnesMoeChatEncoder::encode(
    const std::vector<ChatMessage>& raw_messages,
    const JsonValue& tools,
    bool add_generation_prompt,
    const std::string& reasoning_effort,
    bool add_identity,
    const std::vector<int>& image_token_counts) {
    std::vector<ChatMessage> msgs;
    msgs.reserve(raw_messages.size() + 3);

    // 1. Reasoning effort system turn
    ChatMessage eff;
    eff.role = "system";
    eff.content = reasoning_instruction(reasoning_effort);
    msgs.push_back(eff);

    // 2. Identity system turn
    if (add_identity) {
        ChatMessage idm;
        idm.role = "system";
        idm.content = kIdentitySystem;
        msgs.push_back(idm);
    }

    // 3. Caller messages (map developer -> system)
    for (auto m : raw_messages) {
        if (m.role == "developer") m.role = "system";
        msgs.push_back(std::move(m));
    }

    bool has_tools = tools.is_arr() && !tools.arr_val.empty();
    int tools_target = has_tools ? 0 : -1;
    std::vector<EncodeSegment> segs;
    size_t img_cursor = 0;

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "system") {
            segs.push_back({"<|im_start|>system\n", true, "sys/role"});
            if (!m.content.empty()) segs.push_back({m.content, false, "sys/content"});
            if (static_cast<int>(i) == tools_target) {
                if (!m.content.empty()) segs.push_back({"\n\n", true, "sys/sep"});
                render_tools_block(segs, tools);
            }
            segs.push_back({"<|im_end|>\n", true, "sys/role"});
        } else if (m.role == "user") {
            segs.push_back({"<|im_start|>user\n", true, "user/role"});
            auto add_image = [&]() {
                int npad = (img_cursor < image_token_counts.size()) ? image_token_counts[img_cursor++] : 64;
                segs.push_back({"<|vision_start|>", true, "user/vis"});
                std::string pads;
                pads.reserve(static_cast<size_t>(npad) * 13);
                for (int p = 0; p < npad; ++p) pads += "<|image_pad|>";
                segs.push_back({pads, true, "user/img"});
                segs.push_back({"<|vision_end|>", true, "user/vis"});
            };
            if (!m.parts.empty()) {
                // Keep the client's content order (text before image, image before
                // text, or mixed), matching the reference chat encoder.
                for (const auto& part : m.parts) {
                    if (part.is_image) add_image();
                    else if (!part.text.empty()) segs.push_back({part.text, false, "user/content"});
                }
            } else {
                for (size_t k = 0; k < m.image_data_uris.size(); ++k) add_image();
                if (!m.content.empty()) segs.push_back({m.content, false, "user/content"});
            }
            segs.push_back({"<|im_end|>\n", true, "user/role"});
        } else if (m.role == "tool") {
            segs.push_back({"<|im_start|>tool\n", true, "tool/role"});
            if (!m.content.empty()) segs.push_back({m.content, false, "tool/content"});
            segs.push_back({"\n<|im_end|>\n", true, "tool/role"});
        } else if (m.role == "assistant") {
            segs.push_back({"<|im_start|>assistant\n", true, "asst/role"});
            segs.push_back({"<think>", true, "asst/think"});
            std::string rt = trim_ws(m.reasoning_content);
            if (!rt.empty()) segs.push_back({rt, false, "asst/think"});
            segs.push_back({"</think>", true, "asst/think"});
            std::string ct = trim_ws(m.content);
            if (!ct.empty()) segs.push_back({ct, false, "asst/content"});
            if (!m.tool_calls.empty()) render_tool_calls(segs, m.tool_calls);
            segs.push_back({"<|im_end|>\n", true, "asst/role"});
        }
    }

    if (add_generation_prompt) {
        segs.push_back({"<|im_start|>assistant\n", true, "gen"});
        segs.push_back({"<think>", true, "gen"});
        if (reasoning_effort == "off") {
            segs.push_back({"</think>", true, "gen"});
        }
    }
    return segs;
}

std::vector<int> AgnesMoeChatEncoder::render_tokens(
    const AgnesTokenizer& tok,
    const std::vector<ChatMessage>& messages,
    const JsonValue& tools,
    bool add_generation_prompt,
    const std::string& reasoning_effort,
    bool add_identity,
    const std::vector<int>& image_token_counts) {
    auto segs = encode(messages, tools, add_generation_prompt, reasoning_effort, add_identity, image_token_counts);
    std::vector<int> ids;
    ids.reserve(512);
    for (const auto& s : segs) {
        auto piece = tok.tokenize_segment(s.text, s.allow_special);
        ids.insert(ids.end(), piece.begin(), piece.end());
    }
    return ids;
}

ParsedAssistantResponse AgnesMoeChatEncoder::parse_assistant_response(const std::string& text, bool starts_in_think) {
    ParsedAssistantResponse res;
    std::string rest = text;

    // 1. Extract thinking block
    if (starts_in_think) {
        size_t close_pos = rest.find("</think>");
        if (close_pos != std::string::npos) {
            res.reasoning_content = trim_ws(rest.substr(0, close_pos));
            rest = rest.substr(close_pos + 8);
        } else {
            // Still inside think block
            res.reasoning_content = trim_ws(rest);
            return res;
        }
    } else {
        size_t open_pos = rest.find("<think>");
        if (open_pos != std::string::npos) {
            size_t close_pos = rest.find("</think>", open_pos + 7);
            if (close_pos != std::string::npos) {
                res.reasoning_content = trim_ws(rest.substr(open_pos + 7, close_pos - open_pos - 7));
                rest = rest.substr(0, open_pos) + rest.substr(close_pos + 8);
            }
        }
    }

    // 2. Extract XML <tool_call> blocks matching agnes_moe_detector.py
    static std::atomic<int> call_counter{1};
    std::string cleaned;
    size_t pos = 0;
    while (pos < rest.size()) {
        size_t tc_open = rest.find("<tool_call>", pos);
        if (tc_open == std::string::npos) {
            cleaned += rest.substr(pos);
            break;
        }
        cleaned += rest.substr(pos, tc_open - pos);
        size_t tc_close = rest.find("</tool_call>", tc_open + 11);
        if (tc_close == std::string::npos) break;

        std::string body = rest.substr(tc_open + 11, tc_close - tc_open - 11);
        size_t fn_pos = body.find("<function=");
        if (fn_pos != std::string::npos) {
            size_t fn_end = body.find('>', fn_pos + 10);
            if (fn_end != std::string::npos) {
                std::string fn_name = trim_ws(body.substr(fn_pos + 10, fn_end - fn_pos - 10));
                std::string fn_body = body.substr(fn_end + 1);
                size_t fn_close = fn_body.find("</function>");
                if (fn_close != std::string::npos) fn_body = fn_body.substr(0, fn_close);

                JsonValue args = JsonValue::make_obj();
                size_t pp = 0;
                while ((pp = fn_body.find("<parameter=", pp)) != std::string::npos) {
                    size_t pe = fn_body.find('>', pp + 11);
                    if (pe == std::string::npos) break;
                    std::string pkey = trim_ws(fn_body.substr(pp + 11, pe - pp - 11));
                    size_t pv_start = pe + 1;
                    if (pv_start < fn_body.size() && fn_body[pv_start] == '\n') ++pv_start;
                    size_t p_close = fn_body.find("</parameter>", pv_start);
                    if (p_close == std::string::npos) break;
                    std::string pval = fn_body.substr(pv_start, p_close - pv_start);
                    if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                    if (!pval.empty() && pval.back() == '\r') pval.pop_back();

                    JsonValue parsed;
                    if (json_parse(pval, parsed)) args[pkey] = parsed;
                    else args[pkey] = JsonValue::make_str(pval);
                    pp = p_close + 12;
                }
                ParsedToolCall ptc;
                ptc.id = "call_" + std::to_string(call_counter++);
                ptc.name = fn_name;
                ptc.arguments_json = json_dump(args);
                res.tool_calls.push_back(std::move(ptc));
            }
        }
        pos = tc_close + 12;
    }

    // Strip trailing <|im_end|>
    size_t im_end = cleaned.find("<|im_end|>");
    if (im_end != std::string::npos) cleaned = cleaned.substr(0, im_end);
    res.content = trim_ws(cleaned);
    return res;
}

} // namespace agnes
