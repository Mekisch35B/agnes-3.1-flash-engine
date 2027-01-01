#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace agnes {

struct JsonValue {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    static JsonValue make_null() { return JsonValue{}; }
    static JsonValue make_bool(bool b) { JsonValue v; v.type = Bool; v.bool_val = b; return v; }
    static JsonValue make_num(double d) { JsonValue v; v.type = Number; v.num_val = d; return v; }
    static JsonValue make_str(std::string s) { JsonValue v; v.type = String; v.str_val = std::move(s); return v; }
    static JsonValue make_arr() { JsonValue v; v.type = Array; return v; }
    static JsonValue make_obj() { JsonValue v; v.type = Object; return v; }

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_num() const { return type == Number; }
    bool is_str() const { return type == String; }
    bool is_arr() const { return type == Array; }
    bool is_obj() const { return type == Object; }

    bool has(const std::string& k) const {
        return type == Object && obj_val.find(k) != obj_val.end();
    }
    const JsonValue& at(const std::string& k) const {
        static const JsonValue kNull;
        if (type != Object) return kNull;
        auto it = obj_val.find(k);
        return it == obj_val.end() ? kNull : it->second;
    }
    JsonValue& operator[](const std::string& k) {
        if (type != Object) { type = Object; obj_val.clear(); }
        return obj_val[k];
    }
    const JsonValue& operator[](size_t i) const {
        static const JsonValue kNull;
        if (type != Array || i >= arr_val.size()) return kNull;
        return arr_val[i];
    }
    std::string get_str(const std::string& def = "") const {
        return type == String ? str_val : def;
    }
    double get_num(double def = 0.0) const {
        return type == Number ? num_val : def;
    }
    int64_t get_int(int64_t def = 0) const {
        return type == Number ? static_cast<int64_t>(std::llround(num_val)) : def;
    }
    bool get_bool(bool def = false) const {
        return type == Bool ? bool_val : def;
    }
};

inline void json_escape_into(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    json_escape_into(s, out);
    return out;
}

inline void json_dump_into(const JsonValue& v, std::string& out) {
    switch (v.type) {
        case JsonValue::Null: out += "null"; break;
        case JsonValue::Bool: out += (v.bool_val ? "true" : "false"); break;
        case JsonValue::Number: {
            if (!std::isfinite(v.num_val)) {
                out += "null";
            } else {
                double iv = std::trunc(v.num_val);
                if (iv == v.num_val && std::fabs(v.num_val) < 9e15) {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(iv));
                    out += buf;
                } else {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%.6g", v.num_val);
                    out += buf;
                }
            }
            break;
        }
        case JsonValue::String: json_escape_into(v.str_val, out); break;
        case JsonValue::Array: {
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i) out.push_back(',');
                json_dump_into(v.arr_val[i], out);
            }
            out.push_back(']');
            break;
        }
        case JsonValue::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& kv : v.obj_val) {
                if (!first) out.push_back(',');
                first = false;
                json_escape_into(kv.first, out);
                out.push_back(':');
                json_dump_into(kv.second, out);
            }
            out.push_back('}');
            break;
        }
    }
}

inline std::string json_dump(const JsonValue& v) {
    std::string out;
    out.reserve(256);
    json_dump_into(v, out);
    return out;
}

class JsonParser {
public:
    explicit JsonParser(const char* s, size_t n) : p_(s), end_(s + n) {}

    bool parse(JsonValue& out, std::string* err = nullptr) {
        try {
            skip_ws();
            out = parse_value(0);
            skip_ws();
            if (p_ != end_) {
                if (err) *err = "trailing characters";
                return false;
            }
            return true;
        } catch (const std::exception& e) {
            if (err) *err = e.what();
            return false;
        }
    }

private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    static void append_utf8(uint32_t cp, std::string& out) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        if (end_ - p_ < 4) throw std::runtime_error("truncated unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
            else throw std::runtime_error("invalid hex digit");
        }
        return v;
    }

    std::string parse_string() {
        if (p_ >= end_ || *p_ != '"') throw std::runtime_error("expected '\"'");
        ++p_;
        std::string out;
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return out;
            if (c == '\\') {
                if (p_ >= end_) throw std::runtime_error("truncated escape");
                char e = *p_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (end_ - p_ >= 2 && p_[0] == '\\' && p_[1] == 'u') {
                                const char* save = p_;
                                p_ += 2;
                                uint32_t lo = parse_hex4();
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                } else {
                                    p_ = save;
                                    cp = 0xFFFD;
                                }
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        append_utf8(cp, out);
                        break;
                    }
                    default: throw std::runtime_error("invalid escape");
                }
            } else {
                if (static_cast<unsigned char>(c) < 0x20) throw std::runtime_error("control character in string");
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated string");
    }

    JsonValue parse_number() {
        const char* start = p_;
        if (p_ < end_ && *p_ == '-') ++p_;
        while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        std::string tmp(start, p_ - start);
        char* ep = nullptr;
        double d = std::strtod(tmp.c_str(), &ep);
        if (ep != tmp.c_str() + tmp.size()) throw std::runtime_error("invalid number");
        return JsonValue::make_num(d);
    }

    JsonValue parse_value(int depth) {
        if (depth > 128) throw std::runtime_error("json nesting too deep");
        skip_ws();
        if (p_ >= end_) throw std::runtime_error("unexpected end of json");
        char c = *p_;
        if (c == '"') return JsonValue::make_str(parse_string());
        if (c == '{') {
            ++p_;
            JsonValue obj = JsonValue::make_obj();
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return obj; }
            for (;;) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (p_ >= end_ || *p_ != ':') throw std::runtime_error("expected ':'");
                ++p_;
                obj.obj_val[std::move(k)] = parse_value(depth + 1);
                skip_ws();
                if (p_ >= end_) throw std::runtime_error("unterminated object");
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == '}') { ++p_; return obj; }
                throw std::runtime_error("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p_;
            JsonValue arr = JsonValue::make_arr();
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return arr; }
            for (;;) {
                arr.arr_val.push_back(parse_value(depth + 1));
                skip_ws();
                if (p_ >= end_) throw std::runtime_error("unterminated array");
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == ']') { ++p_; return arr; }
                throw std::runtime_error("expected ',' or ']'");
            }
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4; return JsonValue::make_bool(true);
        }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5; return JsonValue::make_bool(false);
        }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4; return JsonValue::make_null();
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::runtime_error(std::string("unexpected char in json: ") + c);
    }
};

inline bool json_parse(const std::string& s, JsonValue& out, std::string* err = nullptr) {
    JsonParser p(s.data(), s.size());
    return p.parse(out, err);
}

} // namespace agnes
