#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace agnes {

class AgnesTokenizer {
public:
    bool load(const std::string& model_dir, std::string* err = nullptr);

    // Encode text segment.
    // allow_special=true recognizes control tokens like <|im_start|>, <think>, <tool_call>.
    // allow_special=false prevents special-token injection inside user/tool data!
    std::vector<int> tokenize_segment(const std::string& text, bool allow_special = false) const;

    std::string decode_token(int token_id) const;
    const std::string& token_bytes(int token_id) const {
        static const std::string kEmpty;
        if (token_id < 0 || token_id >= static_cast<int>(id_to_bytes_.size())) return kEmpty;
        return id_to_bytes_[token_id];
    }
    std::string decode(const std::vector<int>& ids, bool skip_special = false) const;

    bool is_special(int token_id) const { return token_id >= num_base_tokens_ && token_id < vocab_size_; }
    int vocab_size() const { return vocab_size_; }
    int eos_id() const { return 248046; } // <|im_end|>
    int eot_id() const { return 248044; } // <|endoftext|>

private:
    int num_base_tokens_ = 0;
    int vocab_size_ = 248320;
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int> bytes_to_rank_;
    std::vector<std::pair<std::string, int>> special_tokens_; // sorted longest-first for greedy scan
    std::unordered_map<std::string, int> special_map_;

    void encode_plain_chunk(const char* s, size_t n, std::vector<int>& out) const;
    void bpe_encode_piece(const char* s, size_t n, std::vector<int>& out) const;
    static std::vector<uint8_t> base64_decode(const std::string& in);
};

} // namespace agnes
