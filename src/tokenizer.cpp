#include "tokenizer.hpp"
#include "json.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>

namespace agnes {

std::vector<uint8_t> AgnesTokenizer::base64_decode(const std::string& in) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = T[c];
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

bool AgnesTokenizer::load(const std::string& model_dir, std::string* err) {
    std::string tk_path = model_dir + "/tiktoken.model";
    std::ifstream ifs(tk_path);
    if (!ifs) {
        if (err) *err = "failed to open " + tk_path;
        return false;
    }

    id_to_bytes_.assign(248320, "");
    bytes_to_rank_.reserve(300000);

    std::string line;
    int max_id = -1;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string b64 = line.substr(0, sp);
        int rank = std::atoi(line.c_str() + sp + 1);
        auto raw = base64_decode(b64);
        std::string tok(reinterpret_cast<const char*>(raw.data()), raw.size());
        if (rank >= 0 && rank < 248320) {
            id_to_bytes_[rank] = tok;
            bytes_to_rank_[tok] = rank;
            if (rank > max_id) max_id = rank;
        }
    }
    num_base_tokens_ = max_id + 1;
    vocab_size_ = num_base_tokens_ + 276; // 248044 + 276 = 248320
    id_to_bytes_.resize(vocab_size_);

    // Load known special tokens from tokenizer_config.json
    std::string cfg_str;
    if (SafetensorsIndex::read_entire_file(model_dir + "/tokenizer_config.json", cfg_str)) {
        JsonValue cfg;
        if (json_parse(cfg_str, cfg)) {
            const auto& dec = cfg.at("added_tokens_decoder");
            if (dec.is_obj()) {
                for (const auto& kv : dec.obj_val) {
                    int id = std::atoi(kv.first.c_str());
                    std::string content = kv.second.at("content").get_str();
                    if (id >= num_base_tokens_ && id < vocab_size_ && !content.empty()) {
                        id_to_bytes_[id] = content;
                        special_map_[content] = id;
                    }
                }
            }
        }
    }
    // Fill remaining reserved slots
    for (int id = num_base_tokens_; id < vocab_size_; ++id) {
        if (id_to_bytes_[id].empty()) {
            std::string s = "<|reserved_token_" + std::to_string(id) + "|>";
            id_to_bytes_[id] = s;
            special_map_[s] = id;
        }
    }

    special_tokens_.clear();
    special_tokens_.reserve(special_map_.size());
    for (const auto& kv : special_map_) special_tokens_.push_back(kv);
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return true;
}

// Lightweight UTF-8 decoder returning codepoint and byte length
static uint32_t next_utf8(const char* s, size_t n, size_t pos, size_t& len) {
    unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) { len = 1; return c; }
    if ((c & 0xE0) == 0xC0 && pos + 1 < n) {
        len = 2;
        return ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < n) {
        len = 3;
        return ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < n) {
        len = 4;
        return ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
               ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
    }
    len = 1;
    return c;
}

static bool is_cp_letter_or_mark(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    if (cp >= 0xC0 && cp <= 0x024F) return true;   // Latin Extended
    if (cp >= 0x0300 && cp <= 0x036F) return true; // Combining marks
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek & Cyrillic
    if (cp >= 0x0590 && cp <= 0x08FF) return true; // Hebrew/Arabic
    if (cp >= 0x0900 && cp <= 0x1FFF) return true; // Indic/Thai/etc.
    if (cp >= 0x3040 && cp <= 0x30FF) return true; // Hiragana/Katakana
    if (cp >= 0x3400 && cp <= 0x9FFF) return true; // CJK Unified
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat
    if (cp >= 0x20000 && cp <= 0x2FFFF) return true;
    return false;
}

static bool is_cp_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

static bool is_cp_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f' || cp == 0xA0;
}

static bool is_cp_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

static char lower_ascii(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

// Match AgnesMoeTokenizer pretokenize regex:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
void AgnesTokenizer::encode_plain_chunk(const char* s, size_t n, std::vector<int>& out) const {
    size_t i = 0;
    while (i < n) {
        // 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (s[i] == '\'' && i + 1 < n) {
            char c1 = lower_ascii(s[i + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                bpe_encode_piece(s + i, 2, out); i += 2; continue;
            }
            if (i + 2 < n) {
                char c2 = lower_ascii(s[i + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    bpe_encode_piece(s + i, 3, out); i += 3; continue;
                }
            }
        }

        size_t clen = 1;
        uint32_t cp = next_utf8(s, n, i, clen);

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_cp_letter_or_mark(cp)) {
            size_t j = i + clen;
            while (j < n) {
                size_t l2 = 1; uint32_t cp2 = next_utf8(s, n, j, l2);
                if (!is_cp_letter_or_mark(cp2)) break;
                j += l2;
            }
            bpe_encode_piece(s + i, j - i, out);
            i = j;
            continue;
        }
        if (!is_cp_newline(cp) && !is_cp_number(cp) && i + clen < n) {
            size_t l2 = 1; uint32_t cp2 = next_utf8(s, n, i + clen, l2);
            if (is_cp_letter_or_mark(cp2)) {
                size_t j = i + clen + l2;
                while (j < n) {
                    size_t l3 = 1; uint32_t cp3 = next_utf8(s, n, j, l3);
                    if (!is_cp_letter_or_mark(cp3)) break;
                    j += l3;
                }
                bpe_encode_piece(s + i, j - i, out);
                i = j;
                continue;
            }
        }

        // 3. \p{N} (single digit!)
        if (is_cp_number(cp)) {
            bpe_encode_piece(s + i, clen, out);
            i += clen;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (cp == ' ' && i + 1 < n) {
            size_t l2 = 1; uint32_t cp2 = next_utf8(s, n, i + 1, l2);
            if (!is_cp_space(cp2) && !is_cp_letter_or_mark(cp2) && !is_cp_number(cp2)) {
                size_t j = i + 1 + l2;
                while (j < n) {
                    size_t l3 = 1; uint32_t cp3 = next_utf8(s, n, j, l3);
                    if (is_cp_space(cp3) || is_cp_letter_or_mark(cp3) || is_cp_number(cp3)) break;
                    j += l3;
                }
                while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
                bpe_encode_piece(s + i, j - i, out);
                i = j;
                continue;
            }
        }
        if (!is_cp_space(cp) && !is_cp_letter_or_mark(cp) && !is_cp_number(cp)) {
            size_t j = i + clen;
            while (j < n) {
                size_t l2 = 1; uint32_t cp2 = next_utf8(s, n, j, l2);
                if (is_cp_space(cp2) || is_cp_letter_or_mark(cp2) || is_cp_number(cp2)) break;
                j += l2;
            }
            while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
            bpe_encode_piece(s + i, j - i, out);
            i = j;
            continue;
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        size_t j = i;
        size_t last_nl = std::string::npos;
        while (j < n) {
            size_t l2 = 1; uint32_t cp2 = next_utf8(s, n, j, l2);
            if (!is_cp_space(cp2)) break;
            if (is_cp_newline(cp2)) last_nl = j + l2;
            j += l2;
        }
        if (last_nl != std::string::npos) {
            bpe_encode_piece(s + i, last_nl - i, out);
            i = last_nl;
        } else if (j - i > 1 && j < n) {
            // \s+(?!\S) leaves the last single space to attach to the next token
            size_t take = j - i - 1;
            bpe_encode_piece(s + i, take, out);
            i += take;
        } else {
            bpe_encode_piece(s + i, j - i, out);
            i = j;
        }
    }
}

void AgnesTokenizer::bpe_encode_piece(const char* s, size_t n, std::vector<int>& out) const {
    if (n == 0) return;
    // Fast path: whole piece in vocab
    if (n <= 64) {
        std::string whole(s, n);
        auto it = bytes_to_rank_.find(whole);
        if (it != bytes_to_rank_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    if (n == 1) {
        auto it = bytes_to_rank_.find(std::string(s, 1));
        if (it != bytes_to_rank_.end()) out.push_back(it->second);
        return;
    }

    // Standard byte-level tiktoken BPE merging (rank order)
    std::vector<size_t> parts;
    parts.reserve(n + 1);
    for (size_t i = 0; i <= n; ++i) parts.push_back(i);

    std::string key;
    while (parts.size() > 2) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_idx = 0;
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            key.assign(s + parts[i], parts[i + 2] - parts[i]);
            auto it = bytes_to_rank_.find(key);
            if (it != bytes_to_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == std::numeric_limits<int>::max()) break;
        parts.erase(parts.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        key.assign(s + parts[i], parts[i + 1] - parts[i]);
        auto it = bytes_to_rank_.find(key);
        if (it != bytes_to_rank_.end()) {
            out.push_back(it->second);
        } else {
            // Byte fallback
            for (size_t b = parts[i]; b < parts[i + 1]; ++b) {
                std::string one(1, s[b]);
                auto bit = bytes_to_rank_.find(one);
                if (bit != bytes_to_rank_.end()) out.push_back(bit->second);
            }
        }
    }
}

std::vector<int> AgnesTokenizer::tokenize_segment(const std::string& text, bool allow_special) const {
    std::vector<int> out;
    if (text.empty()) return out;
    if (!allow_special) {
        encode_plain_chunk(text.data(), text.size(), out);
        return out;
    }

    size_t pos = 0;
    size_t chunk_start = 0;
    while (pos < text.size()) {
        int matched_id = -1;
        size_t matched_len = 0;
        if (text[pos] == '<') {
            for (const auto& [tok, id] : special_tokens_) {
                if (pos + tok.size() <= text.size() &&
                    text.compare(pos, tok.size(), tok) == 0) {
                    matched_id = id;
                    matched_len = tok.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > chunk_start) {
                encode_plain_chunk(text.data() + chunk_start, pos - chunk_start, out);
            }
            out.push_back(matched_id);
            pos += matched_len;
            chunk_start = pos;
        } else {
            ++pos;
        }
    }
    if (chunk_start < text.size()) {
        encode_plain_chunk(text.data() + chunk_start, text.size() - chunk_start, out);
    }
    return out;
}

std::string AgnesTokenizer::decode_token(int token_id) const {
    if (token_id < 0 || token_id >= static_cast<int>(id_to_bytes_.size())) return "";
    return id_to_bytes_[token_id];
}

std::string AgnesTokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
    std::string out;
    for (int id : ids) {
        if (skip_special && is_special(id)) continue;
        out += decode_token(id);
    }
    return out;
}

} // namespace agnes
