#include "nanaa_formats.hpp"
#include "nanaa_sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace nanaa {

namespace {

inline bool is_ident_start(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

inline bool is_ident_char(char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9') || c == '-';
}

inline bool is_unquoted_str_char(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '.' || c == '/' || c == '@' || c == ':' || c == '+' || c == '-';
}

bool is_reserved(const std::string& s) {
    return s == "true" || s == "false" || s == "null";
}

bool is_number_lexeme(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
        if (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    return i == s.size();
}

std::string json_escape(const std::string& s) {
    std::string out = "\"";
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
                    out += static_cast<char>(c);
                }
        }
    }
    out += "\"";
    return out;
}

bool can_omit_quotes(const std::string& s) {
    if (s.empty() || is_reserved(s) || is_number_lexeme(s)) return false;
    if (s.find("//") != std::string::npos || s.find("/*") != std::string::npos) return false;
    for (char c : s) {
        if (!is_unquoted_str_char(c)) return false;
    }
    return true;
}

bool is_ident_string(const std::string& s) {
    if (s.empty() || !is_ident_start(s[0])) return false;
    for (size_t i = 1; i < s.size(); ++i) {
        if (!is_ident_char(s[i])) return false;
    }
    return true;
}

std::string format_double(double v) {
    if (v == 0.0) return "0";
    std::ostringstream oss;
    oss << std::setprecision(17) << v;
    return oss.str();
}

class Parser {
public:
    Parser(const std::string& text, bool allow_comments)
        : text_(text), allow_comments_(allow_comments) {}

    bool parse_nqon_root(NqValue& out, std::string& err) {
        skip_ws_and_comments(err);
        if (!err.empty()) return false;
        if (i_ < text_.size() && text_[i_] == '{') {
            if (!parse_object(true, 0, out, err)) return false;
        } else {
            if (!parse_object(false, 0, out, err)) return false;
        }
        skip_ws_and_comments(err);
        if (!err.empty()) return false;
        if (i_ != text_.size()) {
            err = "unexpected trailing input in NQON";
            return false;
        }
        return true;
    }

    bool parse_nqonl_root(NqValue& out, std::string& err) {
        skip_ws_only();
        if (i_ == text_.size()) {
            err = "blank NQONL record";
            return false;
        }
        // Check if implicit top-level object (key= or key{)
        size_t save = i_;
        bool implicit = false;
        std::string tmp_key;
        std::string tmp_err;
        if (parse_key(tmp_key, tmp_err)) {
            skip_ws_only();
            if (i_ < text_.size() && (text_[i_] == '=' || text_[i_] == '{')) {
                implicit = true;
            }
        }
        i_ = save;

        if (implicit) {
            if (!parse_object(false, 0, out, err)) return false;
        } else {
            if (!parse_value(0, out, err)) return false;
        }
        skip_ws_only();
        if (i_ != text_.size()) {
            err = "unexpected trailing input in NQONL record";
            return false;
        }
        return true;
    }

private:
    static constexpr int MAX_DEPTH = 32;
    const std::string& text_;
    bool allow_comments_;
    size_t i_ = 0;

    void skip_ws_only() {
        while (i_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[i_]))) ++i_;
    }

    void skip_ws_and_comments(std::string& err) {
        for (;;) {
            skip_ws_only();
            if (i_ + 1 < text_.size() && text_[i_] == '/' && text_[i_ + 1] == '/') {
                if (!allow_comments_) { err = "comments not allowed in NQONL"; return; }
                i_ += 2;
                while (i_ < text_.size() && text_[i_] != '\n') ++i_;
                continue;
            }
            if (i_ + 1 < text_.size() && text_[i_] == '/' && text_[i_ + 1] == '*') {
                if (!allow_comments_) { err = "comments not allowed in NQONL"; return; }
                i_ += 2;
                bool closed = false;
                while (i_ + 1 < text_.size()) {
                    if (text_[i_] == '*' && text_[i_ + 1] == '/') {
                        i_ += 2;
                        closed = true;
                        break;
                    }
                    ++i_;
                }
                if (!closed) { err = "unterminated block comment"; return; }
                continue;
            }
            break;
        }
    }

    bool parse_string(std::string& out, std::string& err) {
        if (i_ >= text_.size() || text_[i_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++i_;
        out.clear();
        while (i_ < text_.size()) {
            char c = text_[i_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) {
                err = "unescaped control character in string";
                return false;
            }
            if (c == '\\') {
                if (i_ >= text_.size()) { err = "unterminated escape"; return false; }
                char e = text_[i_++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (i_ + 4 > text_.size()) { err = "incomplete \\u escape"; return false; }
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = text_[i_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else { err = "invalid hex in \\u escape"; return false; }
                        }
                        if (cp < 0x80) {
                            out += static_cast<char>(cp);
                        } else if (cp < 0x800) {
                            out += static_cast<char>(0xc0 | (cp >> 6));
                            out += static_cast<char>(0x80 | (cp & 0x3f));
                        } else {
                            out += static_cast<char>(0xe0 | (cp >> 12));
                            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
                            out += static_cast<char>(0x80 | (cp & 0x3f));
                        }
                        break;
                    }
                    default: err = "invalid escape sequence"; return false;
                }
            } else {
                out += c;
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_key(std::string& key, std::string& err) {
        skip_ws_and_comments(err);
        if (!err.empty()) return false;
        if (i_ < text_.size() && text_[i_] == '"') {
            return parse_string(key, err);
        }
        if (i_ >= text_.size() || !is_ident_start(text_[i_])) {
            err = "expected key";
            return false;
        }
        size_t start = i_++;
        while (i_ < text_.size() && is_ident_char(text_[i_])) ++i_;
        key = text_.substr(start, i_ - start);
        return true;
    }

    bool parse_object(bool braced, int depth, NqValue& out, std::string& err) {
        if (depth >= MAX_DEPTH) { err = "nesting depth limit exceeded"; return false; }
        if (braced) {
            if (i_ >= text_.size() || text_[i_] != '{') { err = "expected '{'"; return false; }
            ++i_;
        }
        out = NqValue::make_object();
        std::set<std::string> seen;
        for (;;) {
            skip_ws_and_comments(err);
            if (!err.empty()) return false;
            if (braced && i_ < text_.size() && text_[i_] == '}') {
                ++i_;
                return true;
            }
            if (i_ >= text_.size()) {
                if (braced) { err = "expected '}'"; return false; }
                return true;
            }
            std::string key;
            if (!parse_key(key, err)) return false;
            skip_ws_and_comments(err);
            if (!err.empty()) return false;
            NqValue val;
            if (i_ < text_.size() && text_[i_] == '=') {
                ++i_;
                if (!parse_value(depth + 1, val, err)) return false;
            } else if (i_ < text_.size() && text_[i_] == '{') {
                if (!parse_object(true, depth + 1, val, err)) return false;
            } else {
                err = "expected '=' or '{' after key '" + key + "'";
                return false;
            }
            if (!seen.insert(key).second) {
                err = "duplicate key '" + key + "'";
                return false;
            }
            out.obj_val.emplace_back(std::move(key), std::move(val));
            skip_ws_and_comments(err);
            if (!err.empty()) return false;
            if (i_ < text_.size() && text_[i_] == ',') ++i_;
        }
    }

    bool parse_value(int depth, NqValue& out, std::string& err) {
        skip_ws_and_comments(err);
        if (!err.empty()) return false;
        if (i_ >= text_.size()) { err = "unexpected end of input"; return false; }
        char c = text_[i_];
        if (c == '"') {
            std::string s;
            if (!parse_string(s, err)) return false;
            out = NqValue::make_string(std::move(s));
            return true;
        }
        if (c == '{') {
            return parse_object(true, depth, out, err);
        }
        if (c == '[') {
            if (depth >= MAX_DEPTH) { err = "nesting depth limit exceeded"; return false; }
            ++i_;
            out = NqValue::make_array();
            for (;;) {
                skip_ws_and_comments(err);
                if (!err.empty()) return false;
                if (i_ < text_.size() && text_[i_] == ']') {
                    ++i_;
                    return true;
                }
                if (i_ >= text_.size()) { err = "expected ']'"; return false; }
                NqValue elem;
                if (!parse_value(depth + 1, elem, err)) return false;
                out.arr_val.push_back(std::move(elem));
                skip_ws_and_comments(err);
                if (!err.empty()) return false;
                if (i_ < text_.size() && text_[i_] == ',') ++i_;
            }
        }
        size_t start = i_;
        while (i_ < text_.size()) {
            char ch = text_[i_];
            if (std::isspace(static_cast<unsigned char>(ch)) ||
                ch == ',' || ch == ']' || ch == '=' || ch == '}' || ch == '{' || ch == '[') {
                break;
            }
            ++i_;
        }
        if (i_ == start) { err = "expected value"; return false; }
        std::string tok = text_.substr(start, i_ - start);
        if (tok == "true") { out = NqValue::make_bool(true); return true; }
        if (tok == "false") { out = NqValue::make_bool(false); return true; }
        if (tok == "null") { out = NqValue::make_null(); return true; }
        if (is_number_lexeme(tok)) {
            if (tok.find('.') == std::string::npos && tok.find('e') == std::string::npos && tok.find('E') == std::string::npos) {
                try {
                    size_t pos = 0;
                    long long v = std::stoll(tok, &pos, 10);
                    if (pos == tok.size()) {
                        out = NqValue::make_int(static_cast<int64_t>(v));
                        return true;
                    }
                } catch (...) {}
            }
            try {
                size_t pos = 0;
                double d = std::stod(tok, &pos);
                if (pos == tok.size() && std::isfinite(d)) {
                    out = NqValue::make_double(d);
                    return true;
                }
            } catch (...) {}
            err = "invalid numeric literal: " + tok;
            return false;
        }
        if (tok.find("//") != std::string::npos || tok.find("/*") != std::string::npos) {
            err = "comments not allowed inside unquoted token";
            return false;
        }
        for (char ch : tok) {
            if (!is_unquoted_str_char(ch)) {
                err = "invalid unquoted token: " + tok;
                return false;
            }
        }
        out = NqValue::make_string(std::move(tok));
        return true;
    }
};

std::string stringify_nqon_impl(const NqValue& v, int depth) {
    switch (v.kind) {
        case NqValue::Kind::Null: return "null";
        case NqValue::Kind::Bool: return v.bool_val ? "true" : "false";
        case NqValue::Kind::Int: return std::to_string(v.int_val);
        case NqValue::Kind::Double: return format_double(v.double_val);
        case NqValue::Kind::String: return can_omit_quotes(v.str_val) ? v.str_val : json_escape(v.str_val);
        case NqValue::Kind::Array: {
            std::string s = "[";
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) s += ' ';
                s += stringify_nqon_impl(v.arr_val[i], depth + 1);
            }
            s += "]";
            return s;
        }
        case NqValue::Kind::Object: {
            std::string inner;
            for (size_t i = 0; i < v.obj_val.size(); ++i) {
                if (i > 0) inner += ' ';
                const auto& k = v.obj_val[i].first;
                const auto& val = v.obj_val[i].second;
                inner += is_ident_string(k) ? k : json_escape(k);
                std::string vs = stringify_nqon_impl(val, depth + 1);
                if (!vs.empty() && vs[0] == '{') {
                    inner += vs;
                } else {
                    inner += '=';
                    inner += vs;
                }
            }
            if (depth == 0 && !inner.empty()) return inner;
            return "{" + inner + "}";
        }
    }
    return "null";
}

std::string stringify_nqonl_impl(const NqValue& v, int depth, bool legacy) {
    switch (v.kind) {
        case NqValue::Kind::Null: return "null";
        case NqValue::Kind::Bool: return v.bool_val ? "true" : "false";
        case NqValue::Kind::Int: return std::to_string(v.int_val);
        case NqValue::Kind::Double: return format_double(v.double_val);
        case NqValue::Kind::String: return can_omit_quotes(v.str_val) ? v.str_val : json_escape(v.str_val);
        case NqValue::Kind::Array: {
            std::string s = "[";
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) s += ' ';
                s += stringify_nqonl_impl(v.arr_val[i], depth + 1, legacy);
            }
            s += "]";
            return s;
        }
        case NqValue::Kind::Object: {
            std::string inner;
            for (size_t i = 0; i < v.obj_val.size(); ++i) {
                if (i > 0) inner += ' ';
                const auto& k = v.obj_val[i].first;
                const auto& val = v.obj_val[i].second;
                inner += is_ident_string(k) ? k : json_escape(k);
                std::string vs = stringify_nqonl_impl(val, depth + 1, legacy);
                if (legacy) {
                    inner += " = ";
                    inner += vs;
                } else if (!vs.empty() && vs[0] == '{') {
                    inner += vs;
                } else {
                    inner += '=';
                    inner += vs;
                }
            }
            if (!legacy && depth == 0 && !inner.empty()) return inner;
            return "{" + inner + "}";
        }
    }
    return "null";
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (i * 8);
    return v;
}
inline void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffU);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffU);
}
inline void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffU);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffU);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xffU);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xffU);
}
inline void write_u64_le(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xffU);
}

inline uint64_t align_up(uint64_t val, uint64_t boundary) {
    uint64_t rem = val % boundary;
    return rem == 0 ? val : val + boundary - rem;
}

float f16_to_f32(uint16_t h) {
    uint32_t s = (h & 0x8000U) ? 1U : 0U;
    uint32_t e = (h >> 10) & 0x1fU;
    uint32_t m = h & 0x3ffU;
    float val = 0.0f;
    if (e == 0) {
        val = std::ldexp(static_cast<float>(m), -24);
    } else if (e == 31) {
        val = m ? NAN : INFINITY;
    } else {
        val = std::ldexp(static_cast<float>(1024 + m), static_cast<int>(e) - 25);
    }
    return s ? -val : val;
}

}  // namespace

bool parse_nqon(const std::string& text, NqValue& out, std::string& err) {
    err.clear();
    Parser p(text, true);
    return p.parse_nqon_root(out, err);
}

std::string stringify_nqon(const NqValue& v) {
    return stringify_nqon_impl(v, 0);
}

bool parse_nqonl_record(const std::string& line, NqValue& out, std::string& err) {
    err.clear();
    if (line.find('\r') != std::string::npos || line.find('\n') != std::string::npos) {
        err = "raw newline in NQONL record";
        return false;
    }
    Parser p(line, false);
    return p.parse_nqonl_root(out, err);
}

std::string stringify_nqonl_record(const NqValue& v, bool legacy) {
    return stringify_nqonl_impl(v, 0, legacy);
}

bool parse_nqsv(const std::string& text, NqsvTable& out, std::string& err,
                char separator, bool has_header, bool quotes, bool inherit) {
    err.clear();
    out.columns.clear();
    out.rows.clear();
    if (text.empty()) return !has_header;

    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t pos = text.find('\n', start);
        if (pos == std::string::npos) pos = text.size();
        std::string line = text.substr(start, pos - start);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (pos == text.size() && line.empty()) break;
        if (line.empty()) {
            err = "blank NQSV record";
            return false;
        }
        lines.push_back(std::move(line));
        start = pos + 1;
    }
    if (lines.empty()) return !has_header;

    auto split_row = [&](const std::string& line, std::vector<std::string>& cells) -> bool {
        cells.clear();
        size_t i = 0;
        if (separator == ' ') {
            while (i < line.size()) {
                while (i < line.size() && line[i] == ' ') ++i;
                if (i >= line.size()) break;
                if (quotes && line[i] == '"') {
                    ++i;
                    std::string cell;
                    bool closed = false;
                    while (i < line.size()) {
                        if (line[i] == '"') {
                            if (i + 1 < line.size() && line[i + 1] == '"') {
                                cell += '"';
                                i += 2;
                            } else {
                                ++i;
                                closed = true;
                                break;
                            }
                        } else {
                            cell += line[i++];
                        }
                    }
                    if (!closed) { err = "unterminated quoted NQSV cell"; return false; }
                    if (i < line.size() && line[i] != ' ') { err = "unexpected character after quoted NQSV cell"; return false; }
                    cells.push_back(std::move(cell));
                } else {
                    size_t s = i;
                    while (i < line.size() && line[i] != ' ') ++i;
                    cells.push_back(line.substr(s, i - s));
                }
            }
        } else {
            for (;;) {
                if (quotes && i < line.size() && line[i] == '"') {
                    ++i;
                    std::string cell;
                    bool closed = false;
                    while (i < line.size()) {
                        if (line[i] == '"') {
                            if (i + 1 < line.size() && line[i + 1] == '"') {
                                cell += '"';
                                i += 2;
                            } else {
                                ++i;
                                closed = true;
                                break;
                            }
                        } else {
                            cell += line[i++];
                        }
                    }
                    if (!closed) { err = "unterminated quoted NQSV cell"; return false; }
                    cells.push_back(std::move(cell));
                    if (i >= line.size()) break;
                    if (line[i] != separator) { err = "expected separator after quoted NQSV cell"; return false; }
                    ++i;
                } else {
                    size_t s = i;
                    while (i < line.size() && line[i] != separator) ++i;
                    cells.push_back(line.substr(s, i - s));
                    if (i >= line.size()) break;
                    ++i;
                }
            }
        }
        return true;
    };

    size_t data_start = 0;
    if (has_header) {
        if (!split_row(lines[0], out.columns)) return false;
        if (out.columns.empty()) { err = "empty NQSV header"; return false; }
        std::set<std::string> seen;
        for (const auto& c : out.columns) {
            if (c.empty() || !seen.insert(c).second) {
                err = "invalid or duplicate NQSV column name";
                return false;
            }
        }
        data_start = 1;
    }

    size_t width = out.columns.size();
    for (size_t r = data_start; r < lines.size(); ++r) {
        std::vector<std::string> row;
        if (!split_row(lines[r], row)) return false;
        if (width == 0) width = row.size();
        if (row.size() > width) {
            err = "excess cells in NQSV row";
            return false;
        }
        if (row.size() < width) {
            if (!inherit || out.rows.empty() || row.empty()) {
                err = "missing cells in NQSV row";
                return false;
            }
            const auto& prev = out.rows.back();
            while (row.size() < width) {
                row.push_back(prev[row.size()]);
            }
        }
        out.rows.push_back(std::move(row));
    }
    return true;
}

bool decode_nqnx(const std::vector<uint8_t>& bytes, NqnxContainer& out, std::string& err) {
    err.clear();
    if (bytes.size() < 64) { err = "NQNX container smaller than 64-byte header"; return false; }
    if (bytes[0] != 'N' || bytes[1] != 'Q' || bytes[2] != 'N' || bytes[3] != 'X') {
        err = "invalid NQNX magic";
        return false;
    }
    uint16_t version = read_u16_le(bytes.data() + 4);
    uint16_t header_size = read_u16_le(bytes.data() + 6);
    if (version != 1 || header_size != 64) {
        err = "unsupported NQNX version or header size";
        return false;
    }
    out.flags = read_u32_le(bytes.data() + 8);
    out.container_kind = read_u16_le(bytes.data() + 12);
    out.abi_version = read_u16_le(bytes.data() + 14);
    out.schema_id = read_u32_le(bytes.data() + 16);
    uint32_t sec_count = read_u32_le(bytes.data() + 20);
    uint64_t dir_offset = read_u64_le(bytes.data() + 24);
    uint64_t dir_bytes = read_u64_le(bytes.data() + 32);
    uint64_t payload_offset = read_u64_le(bytes.data() + 40);
    uint64_t payload_bytes = read_u64_le(bytes.data() + 48);
    uint64_t expected_hash = read_u64_le(bytes.data() + 56);

    if (dir_offset != 64 || dir_bytes != static_cast<uint64_t>(sec_count) * 32ULL) {
        err = "invalid NQNX directory bounds";
        return false;
    }
    if (payload_offset < dir_offset + dir_bytes || payload_offset + payload_bytes > bytes.size()) {
        err = "invalid NQNX payload bounds";
        return false;
    }
    uint64_t actual_hash = fnv1a_64(bytes.data() + payload_offset, static_cast<size_t>(payload_bytes));
    if (actual_hash != expected_hash) {
        err = "NQNX FNV-1a-64 payload hash mismatch";
        return false;
    }

    out.sections.clear();
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (uint32_t i = 0; i < sec_count; ++i) {
        const uint8_t* e = bytes.data() + dir_offset + static_cast<size_t>(i) * 32;
        NqnxSection s;
        s.kind = read_u16_le(e + 0);
        s.flags = read_u16_le(e + 2);
        s.alignment = read_u32_le(e + 4);
        s.offset = read_u64_le(e + 8);
        uint64_t sz = read_u64_le(e + 16);
        s.element_count = read_u64_le(e + 24);
        if (s.alignment == 0 || (s.alignment & (s.alignment - 1)) != 0 || (s.offset % s.alignment) != 0) {
            err = "invalid NQNX section alignment";
            return false;
        }
        if (s.offset < payload_offset || s.offset + sz > payload_offset + payload_bytes) {
            err = "NQNX section outside payload";
            return false;
        }
        s.bytes.assign(bytes.begin() + static_cast<ptrdiff_t>(s.offset),
                       bytes.begin() + static_cast<ptrdiff_t>(s.offset + sz));
        ranges.emplace_back(s.offset, s.offset + sz);
        out.sections.push_back(std::move(s));
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            err = "overlapping NQNX sections";
            return false;
        }
    }
    return true;
}

bool encode_nqnx(const NqnxContainer& c, std::vector<uint8_t>& out, std::string& err) {
    err.clear();
    uint64_t dir_bytes = static_cast<uint64_t>(c.sections.size()) * 32ULL;
    uint64_t payload_offset = align_up(64ULL + dir_bytes, 8ULL);
    uint64_t cursor = payload_offset;

    struct Layout { uint64_t offset; };
    std::vector<Layout> layouts(c.sections.size());
    for (size_t i = 0; i < c.sections.size(); ++i) {
        uint32_t a = c.sections[i].alignment ? c.sections[i].alignment : 8;
        if ((a & (a - 1)) != 0) {
            err = "NQNX alignment must be power of two";
            return false;
        }
        cursor = align_up(cursor, a);
        layouts[i].offset = cursor;
        cursor += c.sections[i].bytes.size();
    }

    out.assign(static_cast<size_t>(cursor), 0);
    out[0] = 'N'; out[1] = 'Q'; out[2] = 'N'; out[3] = 'X';
    write_u16_le(out.data() + 4, 1);
    write_u16_le(out.data() + 6, 64);
    write_u32_le(out.data() + 8, c.flags);
    write_u16_le(out.data() + 12, c.container_kind);
    write_u16_le(out.data() + 14, c.abi_version);
    write_u32_le(out.data() + 16, c.schema_id);
    write_u32_le(out.data() + 20, static_cast<uint32_t>(c.sections.size()));
    write_u64_le(out.data() + 24, 64ULL);
    write_u64_le(out.data() + 32, dir_bytes);
    write_u64_le(out.data() + 40, payload_offset);
    write_u64_le(out.data() + 48, cursor - payload_offset);

    for (size_t i = 0; i < c.sections.size(); ++i) {
        const auto& s = c.sections[i];
        uint8_t* e = out.data() + 64 + i * 32;
        write_u16_le(e + 0, s.kind);
        write_u16_le(e + 2, s.flags);
        write_u32_le(e + 4, s.alignment ? s.alignment : 8);
        write_u64_le(e + 8, layouts[i].offset);
        write_u64_le(e + 16, s.bytes.size());
        write_u64_le(e + 24, s.element_count);
        if (!s.bytes.empty()) {
            std::memcpy(out.data() + layouts[i].offset, s.bytes.data(), s.bytes.size());
        }
    }
    uint64_t hash = fnv1a_64(out.data() + payload_offset, static_cast<size_t>(cursor - payload_offset));
    write_u64_le(out.data() + 56, hash);
    return true;
}

size_t dtype_storage_bytes(const std::string& dtype, size_t count) {
    if (dtype == "f32") return count * 4;
    if (dtype == "f16" || dtype == "bf16") return count * 2;
    if (dtype == "i8") return count;
    if (dtype == "i4") return (count + 1) / 2;
    if (dtype == "b158") return (count + 3) / 4;
    return 0;
}

bool unpack_weights_f32(const uint8_t* bytes, size_t len, const std::string& dtype,
                        size_t count, double scale, bool has_scale,
                        std::vector<float>& out, std::string& err) {
    err.clear();
    size_t expected = dtype_storage_bytes(dtype, count);
    if (expected == 0 && count > 0) { err = "unknown dtype: " + dtype; return false; }
    if (len != expected) { err = "weight byte length mismatch"; return false; }

    bool scaled = (dtype == "i8" || dtype == "i4" || dtype == "b158");
    if (scaled && (!has_scale || !std::isfinite(scale) || scale <= 0.0)) {
        err = "invalid quantization scale";
        return false;
    }
    if (!scaled && has_scale) {
        err = "unexpected scale for unquantized dtype";
        return false;
    }

    out.resize(count);
    if (dtype == "f32") {
        for (size_t i = 0; i < count; ++i) {
            uint32_t u = read_u32_le(bytes + i * 4);
            float f;
            std::memcpy(&f, &u, sizeof(f));
            if (!std::isfinite(f)) { err = "nonfinite f32 weight"; return false; }
            out[i] = f;
        }
    } else if (dtype == "f16") {
        for (size_t i = 0; i < count; ++i) {
            float f = f16_to_f32(read_u16_le(bytes + i * 2));
            if (!std::isfinite(f)) { err = "nonfinite f16 weight"; return false; }
            out[i] = f;
        }
    } else if (dtype == "bf16") {
        for (size_t i = 0; i < count; ++i) {
            uint32_t u = static_cast<uint32_t>(read_u16_le(bytes + i * 2)) << 16;
            float f;
            std::memcpy(&f, &u, sizeof(f));
            if (!std::isfinite(f)) { err = "nonfinite bf16 weight"; return false; }
            out[i] = f;
        }
    } else if (dtype == "i8") {
        for (size_t i = 0; i < count; ++i) {
            int8_t q = static_cast<int8_t>(bytes[i]);
            if (q == -128) { err = "noncanonical int8 (-128)"; return false; }
            out[i] = static_cast<float>(static_cast<double>(q) * scale);
        }
    } else if (dtype == "i4") {
        if ((count % 2) != 0 && (bytes[len - 1] & 0xf0U) != 0) {
            err = "noncanonical int4 padding";
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            uint8_t nib = (bytes[i >> 1] >> ((i & 1) * 4)) & 0x0fU;
            if (nib == 8) { err = "noncanonical int4 (-8)"; return false; }
            int8_t q = (nib >= 8) ? static_cast<int8_t>(nib) - 16 : static_cast<int8_t>(nib);
            out[i] = static_cast<float>(static_cast<double>(q) * scale);
        }
    } else if (dtype == "b158") {
        size_t rem = count & 3U;
        if (rem != 0) {
            uint8_t used_mask = static_cast<uint8_t>((1U << (rem * 2U)) - 1U);
            if ((bytes[len - 1] & ~used_mask) != 0) {
                err = "noncanonical b158 padding";
                return false;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            uint8_t code = (bytes[i >> 2] >> ((i & 3U) * 2U)) & 0x03U;
            if (code == 2) { err = "noncanonical b158 code (0b10)"; return false; }
            double q = (code == 1) ? 1.0 : (code == 3) ? -1.0 : 0.0;
            out[i] = static_cast<float>(q * scale);
        }
    }
    return true;
}

bool pack_weights_b158(const float* src, size_t count,
                       std::vector<uint8_t>& out_bytes, double& out_scale, std::string& err) {
    err.clear();
    if (count > 0 && !src) { err = "null weight pointer"; return false; }
    double sum_abs = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(src[i])) { err = "nonfinite weight in b158 quantization"; return false; }
        sum_abs += std::abs(static_cast<double>(src[i]));
    }
    double gamma = (count > 0 && sum_abs > 0.0) ? (sum_abs / static_cast<double>(count)) : 1.0;
    out_scale = gamma;
    size_t packed_len = (count + 3) / 4;
    out_bytes.assign(packed_len, 0);
    for (size_t i = 0; i < count; ++i) {
        double scaled = static_cast<double>(src[i]) / gamma;
        long q = std::lround(scaled);
        uint8_t code = 0;
        if (q >= 1) code = 1;       // +1 -> 0b01
        else if (q <= -1) code = 3; // -1 -> 0b11
        else code = 0;              //  0 -> 0b00
        out_bytes[i >> 2] |= static_cast<uint8_t>(code << ((i & 3U) * 2U));
    }
    return true;
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    err.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "failed to open file for reading: " + path; return false; }
    auto sz = f.tellg();
    if (sz < 0) { err = "failed to stat file: " + path; return false; }
    out.resize(static_cast<size_t>(sz));
    f.seekg(0);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "failed to read file: " + path;
        return false;
    }
    return true;
}

bool write_file_bytes(const std::string& path, const uint8_t* data, size_t len, std::string& err) {
    err.clear();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { err = "failed to open file for writing: " + path; return false; }
    if (len > 0 && !f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len))) {
        err = "failed to write file: " + path;
        return false;
    }
    return true;
}

}  // namespace nanaa
