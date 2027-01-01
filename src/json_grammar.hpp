#pragma once

#include <cstdint>
#include <cstring>
#include <string>

namespace agnes {

// Incremental prefix validator for a single JSON value (object/array/etc.).
// The grammar accepts any byte stream that can still be extended to valid JSON.
// It is a small value type, so candidates can be tested on a copy per token.
struct JsonGrammar {
    enum Expect : uint8_t { E_VALUE, E_KEY_FIRST, E_KEY, E_COLON, E_COMMA_OR_END, E_AFTER_VALUE };
    enum Kind : uint8_t { K_NONE, K_STRING_KEY, K_STRING_VAL, K_NUMBER, K_LITERAL };
    enum NumState : uint8_t { NS_SIGN, NS_ZERO, NS_INT, NS_DOT, NS_FRAC, NS_E, NS_ESIGN, NS_EDIG };

    struct Frame {
        uint8_t is_obj;
        uint8_t has;
    };
    Frame frames[64];
    int depth = 0;
    uint8_t expect = E_VALUE;
    uint8_t kind = K_NONE;
    uint8_t esc = 0;    // 1 = after backslash, 2 = reading unicode hex digits
    uint8_t uni = 0;    // unicode hex digits remaining
    uint8_t lit_id = 0; // 0 true, 1 false, 2 null
    uint8_t lit_pos = 0;
    uint8_t num_state = 0;

    void reset() {
        depth = 0;
        expect = E_VALUE;
        kind = K_NONE;
        esc = 0;
        uni = 0;
        lit_id = 0;
        lit_pos = 0;
        num_state = 0;
    }

    bool complete() const {
        return depth == 0 && expect == E_AFTER_VALUE && kind == K_NONE;
    }

    // True when the stream may stop here (e.g. at end of a number).
    bool can_end() const {
        if (kind == K_NUMBER) {
            JsonGrammar tmp = *this;
            if (!tmp.num_accepting()) return false;
            tmp.kind = K_NONE;
            tmp.finish_value();
            return tmp.complete();
        }
        return complete();
    }

    bool feed(const char* s, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (!feed_char(static_cast<unsigned char>(s[i]))) return false;
        }
        return true;
    }
    bool feed(const std::string& s) { return feed(s.data(), s.size()); }

private:
    bool num_accepting() const {
        return num_state == NS_ZERO || num_state == NS_INT || num_state == NS_FRAC || num_state == NS_EDIG;
    }
    static bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool is_hex(unsigned char c) {
        return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }
    void finish_value() {
        if (depth == 0) {
            expect = E_AFTER_VALUE;
        } else {
            frames[depth - 1].has = 1;
            expect = E_COMMA_OR_END;
        }
    }
    void pop_container() {
        if (depth > 0) depth--;
        finish_value();
    }

    bool feed_char(unsigned char c) {
        if (kind == K_STRING_KEY || kind == K_STRING_VAL) {
            if (esc == 1) {
                if (c == 'u') { esc = 2; uni = 4; return true; }
                if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                    esc = 0;
                    return true;
                }
                return false;
            }
            if (esc == 2) {
                if (!is_hex(c)) return false;
                if (--uni == 0) esc = 0;
                return true;
            }
            if (c == '"') {
                bool was_key = (kind == K_STRING_KEY);
                kind = K_NONE;
                if (was_key) expect = E_COLON;
                else finish_value();
                return true;
            }
            if (c == '\\') { esc = 1; return true; }
            if (c < 0x20) return false;
            return true;
        }
        if (kind == K_LITERAL) {
            static const char* kW[] = {"true", "false", "null"};
            const char* w = kW[lit_id];
            if (w[lit_pos] != static_cast<char>(c)) return false;
            if (w[++lit_pos] == '\0') {
                kind = K_NONE;
                finish_value();
            }
            return true;
        }
        if (kind == K_NUMBER) {
            bool cont = false;
            uint8_t ns = num_state;
            switch (num_state) {
                case NS_SIGN:
                    if (c == '0') { num_state = NS_ZERO; cont = true; }
                    else if (c >= '1' && c <= '9') { num_state = NS_INT; cont = true; }
                    else return false;
                    break;
                case NS_ZERO:
                    if (c == '.') { num_state = NS_DOT; cont = true; }
                    else if (c == 'e' || c == 'E') { num_state = NS_E; cont = true; }
                    break;
                case NS_INT:
                    if (is_digit(c)) cont = true;
                    else if (c == '.') { num_state = NS_DOT; cont = true; }
                    else if (c == 'e' || c == 'E') { num_state = NS_E; cont = true; }
                    break;
                case NS_DOT:
                    if (is_digit(c)) { num_state = NS_FRAC; cont = true; }
                    else return false;
                    break;
                case NS_FRAC:
                    if (is_digit(c)) cont = true;
                    else if (c == 'e' || c == 'E') { num_state = NS_E; cont = true; }
                    break;
                case NS_E:
                    if (c == '+' || c == '-') { num_state = NS_ESIGN; cont = true; }
                    else if (is_digit(c)) { num_state = NS_EDIG; cont = true; }
                    else return false;
                    break;
                case NS_ESIGN:
                    if (is_digit(c)) { num_state = NS_EDIG; cont = true; }
                    else return false;
                    break;
                case NS_EDIG:
                    if (is_digit(c)) cont = true;
                    break;
                default:
                    return false;
            }
            if (cont) return true;
            (void)ns;
            if (!num_accepting()) return false;
            kind = K_NONE;
            finish_value();
            return feed_char(c);
        }

        // kind == K_NONE: structural / value start handling.
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') return true;
        switch (expect) {
            case E_AFTER_VALUE:
                return false;
            case E_KEY_FIRST:
                if (c == '}' && depth > 0 && frames[depth - 1].is_obj) { pop_container(); return true; }
                if (c == '"') { kind = K_STRING_KEY; esc = 0; return true; }
                return false;
            case E_KEY:
                if (c == '"') { kind = K_STRING_KEY; esc = 0; return true; }
                return false;
            case E_COLON:
                if (c == ':') { expect = E_VALUE; return true; }
                return false;
            case E_VALUE:
                if (c == '{') {
                    if (depth >= 64) return false;
                    frames[depth++] = {1, 0};
                    expect = E_KEY_FIRST;
                    return true;
                }
                if (c == '[') {
                    if (depth >= 64) return false;
                    frames[depth++] = {0, 0};
                    expect = E_VALUE;
                    return true;
                }
                if (c == ']') {
                    if (depth > 0 && !frames[depth - 1].is_obj && frames[depth - 1].has == 0) {
                        pop_container();
                        return true;
                    }
                    return false;
                }
                if (c == '"') { kind = K_STRING_VAL; esc = 0; return true; }
                if (c == '-') { kind = K_NUMBER; num_state = NS_SIGN; return true; }
                if (c == '0') { kind = K_NUMBER; num_state = NS_ZERO; return true; }
                if (c >= '1' && c <= '9') { kind = K_NUMBER; num_state = NS_INT; return true; }
                if (c == 't') { kind = K_LITERAL; lit_id = 0; lit_pos = 1; return true; }
                if (c == 'f') { kind = K_LITERAL; lit_id = 1; lit_pos = 1; return true; }
                if (c == 'n') { kind = K_LITERAL; lit_id = 2; lit_pos = 1; return true; }
                return false;
            case E_COMMA_OR_END:
                if (depth <= 0) return false;
                if (frames[depth - 1].is_obj) {
                    if (c == ',') { expect = E_KEY; return true; }
                    if (c == '}') { pop_container(); return true; }
                } else {
                    if (c == ',') { expect = E_VALUE; return true; }
                    if (c == ']') { pop_container(); return true; }
                }
                return false;
        }
        return false;
    }
};

} // namespace agnes
