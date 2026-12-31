// C++17 ctypes DLL prototype: Zero-copy KiCad S-expression tokenizer & flat tape parser.
// Targets Stage 0 (src/ddr_router/io/sexp_codec.py & kicad_reader.py).

#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

enum TokKind : uint8_t {
    TOK_LPAREN = 1,
    TOK_RPAREN = 2,
    TOK_SYMBOL = 3,
    TOK_STRING = 4,
    TOK_NUMBER = 5,
};

struct SexpTok {
    uint32_t offset;
    uint32_t length;
    uint8_t kind;
    uint8_t pad[3];
};

static inline bool is_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static inline bool is_num_start(const unsigned char* s, size_t n, size_t i) {
    unsigned char c = s[i];
    if (c >= '0' && c <= '9') return true;
    if ((c == '-' || c == '+') && i + 1 < n) {
        unsigned char d = s[i + 1];
        return (d >= '0' && d <= '9') || d == '.';
    }
    return false;
}

static inline bool looks_like_number(const unsigned char* s, size_t start, size_t end) {
    if (start >= end) return false;
    size_t i = start;
    if (s[i] == '-' || s[i] == '+') ++i;
    if (i >= end) return false;
    bool has_digit = false;
    bool has_dot = false;
    bool has_exp = false;
    for (; i < end; ++i) {
        unsigned char c = s[i];
        if (c >= '0' && c <= '9') {
            has_digit = true;
        } else if (c == '.' && !has_dot && !has_exp) {
            has_dot = true;
        } else if ((c == 'e' || c == 'E') && has_digit && !has_exp) {
            has_exp = true;
            has_digit = false;
            if (i + 1 < end && (s[i + 1] == '-' || s[i + 1] == '+')) ++i;
        } else {
            return false;
        }
    }
    return has_digit;
}

static std::vector<SexpTok> g_tokens;

extern "C" {

// Tokenize a UTF-8 KiCad S-expression document into a flat zero-copy token tape.
// Returns token count (>=0) or -1 on unbalanced parens.
// Writes counts of segments, vias, footprints, and pads encountered as top/sub-list heads.
EXPORT int32_t sexp_tokenize_stats(
    const char* buf,
    int32_t len,
    int32_t* out_segments,
    int32_t* out_vias,
    int32_t* out_footprints,
    int32_t* out_pads,
    int32_t* out_max_depth
) {
    const unsigned char* s = reinterpret_cast<const unsigned char*>(buf);
    const size_t n = static_cast<size_t>(len);
    g_tokens.clear();
    g_tokens.reserve(n / 6 + 64);

    int32_t depth = 0, max_depth = 0;
    int32_t n_seg = 0, n_via = 0, n_fp = 0, n_pad = 0;
    bool expect_head = false;

    size_t i = 0;
    while (i < n) {
        unsigned char c = s[i];
        if (is_ws(c)) {
            ++i;
            continue;
        }
        if (c == '(') {
            g_tokens.push_back({static_cast<uint32_t>(i), 1u, TOK_LPAREN, {0, 0, 0}});
            ++depth;
            if (depth > max_depth) max_depth = depth;
            expect_head = true;
            ++i;
            continue;
        }
        if (c == ')') {
            g_tokens.push_back({static_cast<uint32_t>(i), 1u, TOK_RPAREN, {0, 0, 0}});
            --depth;
            if (depth < 0) return -1;
            expect_head = false;
            ++i;
            continue;
        }
        if (c == '"') {
            const size_t start = i + 1;
            ++i;
            while (i < n) {
                if (s[i] == '\\' && i + 1 < n) {
                    i += 2;
                    continue;
                }
                if (s[i] == '"') break;
                ++i;
            }
            const size_t tlen = i - start;
            g_tokens.push_back({static_cast<uint32_t>(start), static_cast<uint32_t>(tlen), TOK_STRING, {0, 0, 0}});
            if (i < n) ++i;
            expect_head = false;
            continue;
        }
        // Atom (symbol or number)
        const size_t start = i;
        while (i < n && !is_ws(s[i]) && s[i] != '(' && s[i] != ')' && s[i] != '"') {
            ++i;
        }
        const size_t tlen = i - start;
        const uint8_t kind = (is_num_start(s, n, start) && looks_like_number(s, start, i))
            ? TOK_NUMBER
            : TOK_SYMBOL;
        g_tokens.push_back({static_cast<uint32_t>(start), static_cast<uint32_t>(tlen), kind, {0, 0, 0}});
        if (expect_head && kind == TOK_SYMBOL) {
            if (depth == 2) {
                if (tlen == 7 && std::memcmp(s + start, "segment", 7) == 0) ++n_seg;
                else if (tlen == 3 && std::memcmp(s + start, "via", 3) == 0) ++n_via;
                else if (tlen == 9 && std::memcmp(s + start, "footprint", 9) == 0) ++n_fp;
            } else if (depth == 3) {
                if (tlen == 3 && std::memcmp(s + start, "pad", 3) == 0) ++n_pad;
            }
        }
        expect_head = false;
    }
    if (depth != 0) return -1;
    if (out_segments) *out_segments = n_seg;
    if (out_vias) *out_vias = n_via;
    if (out_footprints) *out_footprints = n_fp;
    if (out_pads) *out_pads = n_pad;
    if (out_max_depth) *out_max_depth = max_depth;
    return static_cast<int32_t>(g_tokens.size());
}

// Fast direct extractor for KiCad (segment (start x y) (end x y) (width w) (layer "L") (net N))
// Bypassing Python AST list allocation completely!
static inline double fast_parse_double(const unsigned char* s, size_t start, size_t end) {
    bool neg = false;
    size_t i = start;
    if (i < end && (s[i] == '-' || s[i] == '+')) {
        neg = (s[i] == '-');
        ++i;
    }
    double val = 0.0;
    while (i < end && s[i] >= '0' && s[i] <= '9') {
        val = val * 10.0 + double(s[i] - '0');
        ++i;
    }
    if (i < end && s[i] == '.') {
        ++i;
        double scale = 0.1;
        while (i < end && s[i] >= '0' && s[i] <= '9') {
            val += double(s[i] - '0') * scale;
            scale *= 0.1;
            ++i;
        }
    }
    return neg ? -val : val;
}

static inline int32_t fast_parse_int(const unsigned char* s, size_t start, size_t end) {
    bool neg = false;
    size_t i = start;
    if (i < end && (s[i] == '-' || s[i] == '+')) {
        neg = (s[i] == '-');
        ++i;
    }
    int32_t val = 0;
    while (i < end && s[i] >= '0' && s[i] <= '9') {
        val = val * 10 + int32_t(s[i] - '0');
        ++i;
    }
    return neg ? -val : val;
}

// Extract all top-level (segment ...) records into flat SoA output arrays directly from g_tokens.
EXPORT int32_t sexp_extract_segments(
    const char* buf,
    int32_t max_segs,
    double* out_ax,
    double* out_ay,
    double* out_bx,
    double* out_by,
    double* out_width,
    int32_t* out_net
) {
    const unsigned char* s = reinterpret_cast<const unsigned char*>(buf);
    const size_t nt = g_tokens.size();
    int32_t depth = 0;
    int32_t count = 0;
    for (size_t i = 0; i < nt; ++i) {
        const SexpTok& t = g_tokens[i];
        if (t.kind == TOK_LPAREN) {
            ++depth;
            if (depth == 2 && i + 1 < nt && g_tokens[i + 1].kind == TOK_SYMBOL &&
                g_tokens[i + 1].length == 7 &&
                std::memcmp(s + g_tokens[i + 1].offset, "segment", 7) == 0) {
                double ax = 0, ay = 0, bx = 0, by = 0, w = 0;
                int32_t net = 0;
                int32_t sub = 1;
                size_t j = i + 2;
                while (j < nt && sub > 0) {
                    const SexpTok& tj = g_tokens[j];
                    if (tj.kind == TOK_LPAREN) {
                        ++sub;
                        if (sub == 2 && j + 1 < nt && g_tokens[j + 1].kind == TOK_SYMBOL) {
                            const SexpTok& hk = g_tokens[j + 1];
                            if (hk.length == 5 && std::memcmp(s + hk.offset, "start", 5) == 0 && j + 3 < nt) {
                                ax = fast_parse_double(s, g_tokens[j + 2].offset, g_tokens[j + 2].offset + g_tokens[j + 2].length);
                                ay = fast_parse_double(s, g_tokens[j + 3].offset, g_tokens[j + 3].offset + g_tokens[j + 3].length);
                            } else if (hk.length == 3 && std::memcmp(s + hk.offset, "end", 3) == 0 && j + 3 < nt) {
                                bx = fast_parse_double(s, g_tokens[j + 2].offset, g_tokens[j + 2].offset + g_tokens[j + 2].length);
                                by = fast_parse_double(s, g_tokens[j + 3].offset, g_tokens[j + 3].offset + g_tokens[j + 3].length);
                            } else if (hk.length == 5 && std::memcmp(s + hk.offset, "width", 5) == 0 && j + 2 < nt) {
                                w = fast_parse_double(s, g_tokens[j + 2].offset, g_tokens[j + 2].offset + g_tokens[j + 2].length);
                            } else if (hk.length == 3 && std::memcmp(s + hk.offset, "net", 3) == 0 && j + 2 < nt) {
                                net = fast_parse_int(s, g_tokens[j + 2].offset, g_tokens[j + 2].offset + g_tokens[j + 2].length);
                            }
                        }
                    } else if (tj.kind == TOK_RPAREN) {
                        --sub;
                    }
                    ++j;
                }
                if (count < max_segs) {
                    out_ax[count] = ax;
                    out_ay[count] = ay;
                    out_bx[count] = bx;
                    out_by[count] = by;
                    out_width[count] = w;
                    out_net[count] = net;
                }
                ++count;
                i = j - 1;
                --depth;
            }
        } else if (t.kind == TOK_RPAREN) {
            --depth;
        }
    }
    return count;
}

EXPORT int32_t sexp_get_token_count() {
    return static_cast<int32_t>(g_tokens.size());
}

}  // extern "C"
