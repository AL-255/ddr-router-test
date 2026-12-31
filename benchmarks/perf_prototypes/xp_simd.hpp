// Portable SIMD & low-level micro-architectural kernels for the XP DDR router.
//
// Dispatch hierarchy (strictly guarded for cross-platform builds):
//   1. ARM64 NEON:  #if defined(_M_ARM64) || defined(__aarch64__)  (<arm_neon.h>)
//   2. x86-64 AVX2: #elif defined(__AVX2__)                        (<immintrin.h>)
//   3. Scalar fallback: #else
//
// All coordinates for fixed-point geometry use int32_t at 0.1 um resolution
// (10000 units == 1.0 mm, range +/-214.7 m without overflow in 32-bit;
//  squared distances use int64_t).

#ifndef XP_SIMD_HPP
#define XP_SIMD_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_M_ARM64) || defined(__aarch64__)
#  define XP_SIMD_NEON 1
#  define XP_SIMD_AVX2 0
#  include <arm_neon.h>
#  if defined(_MSC_VER)
#    include <intrin.h>
#  endif
#elif defined(__AVX2__)
#  define XP_SIMD_NEON 0
#  define XP_SIMD_AVX2 1
#  include <immintrin.h>
#  if defined(_MSC_VER)
#    include <intrin.h>
#  endif
#else
#  define XP_SIMD_NEON 0
#  define XP_SIMD_AVX2 0
#  if defined(_MSC_VER)
#    include <intrin.h>
#  endif
#endif

// Cache-line alignment constant (64 bytes on ARM64 Spark N1X and x86-64).
#ifndef XP_CACHE_LINE
#  define XP_CACHE_LINE 64
#endif

#if defined(_MSC_VER)
#  define XP_FORCEINLINE __forceinline
#  define XP_RESTRICT __restrict
#else
#  define XP_FORCEINLINE inline __attribute__((always_inline))
#  define XP_RESTRICT __restrict__
#endif

namespace xp {

// ---------------------------------------------------------------------------
// 1. Hardware bit-scan / Count Trailing Zeros (ctz64)
// ---------------------------------------------------------------------------
XP_FORCEINLINE unsigned ctz64(uint64_t mask) noexcept {
#if defined(_MSC_VER) && defined(_M_ARM64)
    return _CountTrailingZeros64(mask);
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0;
    _BitScanForward64(&idx, mask);
    return static_cast<unsigned>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctzll(mask));
#else
    unsigned n = 0;
    while ((mask & 1ULL) == 0ULL && n < 64u) {
        mask >>= 1;
        ++n;
    }
    return n;
#endif
}

XP_FORCEINLINE unsigned ctz32(uint32_t mask) noexcept {
#if defined(_MSC_VER) && defined(_M_ARM64)
    return _CountTrailingZeros(mask);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, mask);
    return static_cast<unsigned>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctz(mask));
#else
    unsigned n = 0;
    while ((mask & 1U) == 0U && n < 32u) {
        mask >>= 1;
        ++n;
    }
    return n;
#endif
}

// ---------------------------------------------------------------------------
// 2. Fixed-point int32_t geometry (0.1 um = 1e-4 mm) & 64-byte aligned helpers
// ---------------------------------------------------------------------------
static constexpr double XP_FP_SCALE = 10000.0;      // 0.1 um per LSB
static constexpr double XP_FP_INV_SCALE = 0.0001;   // mm per LSB

XP_FORCEINLINE int32_t mm_to_fp(double mm) noexcept {
    return static_cast<int32_t>(std::llround(mm * XP_FP_SCALE));
}

XP_FORCEINLINE double fp_to_mm(int32_t fp) noexcept {
    return static_cast<double>(fp) * XP_FP_INV_SCALE;
}

XP_FORCEINLINE int64_t fp_dist2(int32_t ax, int32_t ay, int32_t bx, int32_t by) noexcept {
    const int64_t dx = static_cast<int64_t>(bx) - static_cast<int64_t>(ax);
    const int64_t dy = static_cast<int64_t>(by) - static_cast<int64_t>(ay);
    return dx * dx + dy * dy;
}

// Exact fixed-point point-to-segment squared distance (units: (0.1 um)^2).
// Avoids floating-point rounding drift and branch mispredicts inside DRC queries.
XP_FORCEINLINE int64_t fp_point_seg_dist2(
    int32_t px, int32_t py,
    int32_t ax, int32_t ay,
    int32_t bx, int32_t by
) noexcept {
    const int64_t vx = static_cast<int64_t>(bx) - ax;
    const int64_t vy = static_cast<int64_t>(by) - ay;
    const int64_t wx = static_cast<int64_t>(px) - ax;
    const int64_t wy = static_cast<int64_t>(py) - ay;
    const int64_t vv = vx * vx + vy * vy;
    if (vv == 0) {
        return wx * wx + wy * wy;
    }
    const int64_t dot = wx * vx + wy * vy;
    if (dot <= 0) {
        return wx * wx + wy * wy;
    }
    if (dot >= vv) {
        const int64_t ex = static_cast<int64_t>(px) - bx;
        const int64_t ey = static_cast<int64_t>(py) - by;
        return ex * ex + ey * ey;
    }
    // Perpendicular squared distance = (wx*vy - wy*vx)^2 / vv
    // Use double for wide cross^2 to guarantee zero 64-bit overflow for long segments.
    const double cross = static_cast<double>(wx) * static_cast<double>(vy) -
                         static_cast<double>(wy) * static_cast<double>(vx);
    return static_cast<int64_t>(std::llround((cross * cross) / static_cast<double>(vv)));
}

// Compact cache-line friendly cell layout (16 bytes -> 4 cells per 64-byte line,
// vs 24 bytes in baseline Cell struct -> 2.67 cells per 64-byte line).
struct alignas(16) XpCompactCell {
    int32_t owner = 0;      // -1 = keepout, >0 = net id
    uint16_t hist = 0;      // negotiated history cost [0..2500]
    uint16_t busy = 0;      // occupancy count
    uint16_t soft = 0;      // soft spread occupancy
    uint16_t void_pen = 0;  // reference-plane void penalty
    uint8_t neck = 0;       // 1 if inside BGA neckdown box
    uint8_t flags = 0;      // reserved
    uint16_t pad = 0;
};
static_assert(sizeof(XpCompactCell) == 16, "XpCompactCell must be 16 bytes");

// Ultra-compact 8-byte hot cell layout (fits ENTIRE Kintex-7 1080x800x3 = 2.59M
// grid inside 19.8 MB < 25.6 MB Spark N1X L2 cache; 8 cells per 64-byte line!).
// Supports up to 65,534 nets (0=free, 0xFFFF=permanent keepout).
struct alignas(8) XpHotCell8 {
    uint16_t owner = 0;      // 0 = free, 0xFFFF = keepout, 1..65534 = net id
    uint16_t hist = 0;       // negotiated history [0..2500]
    uint16_t busy_neck = 0;  // bit 15 = neck, bits 0..14 = busy count
    uint16_t soft_void = 0;  // bits 0..7 = soft count (sat 255), bits 8..15 = void_pen>>2
    XP_FORCEINLINE bool is_neck() const noexcept { return (busy_neck & 0x8000u) != 0u; }
    XP_FORCEINLINE uint16_t busy() const noexcept { return static_cast<uint16_t>(busy_neck & 0x7FFFu); }
    XP_FORCEINLINE uint8_t soft() const noexcept { return static_cast<uint8_t>(soft_void & 0xFFu); }
    XP_FORCEINLINE uint16_t void_pen() const noexcept { return static_cast<uint16_t>((soft_void >> 8) << 2); }
};
static_assert(sizeof(XpHotCell8) == 8, "XpHotCell8 must be 8 bytes");

// ---------------------------------------------------------------------------
// 3. Hierarchical 64-bit Bitmask Dial Priority Queue (O(1) hardware ctz64 skip)
// ---------------------------------------------------------------------------
// Supports MAX_COST up to 64 * 64 * L0_WORDS = 4096 * 20 = 81920 (covers MAXC = 80000).
// Push: O(1) (set 2 bits). Pop: O(1) (at most 2 hardware ctz64 instructions).
// Zero linear `while (bucket[low].empty()) ++low;` scanning!
template <typename T, int MAX_COST = 80000>
class XpBitmaskDialPQ {
    static constexpr int kL2Words = (MAX_COST + 63) / 64;     // 1250 for 80000
    static constexpr int kL1Words = (kL2Words + 63) / 64;     // 20   for 80000

public:
    XpBitmaskDialPQ() : buckets_(MAX_COST), count_(0), min_hint_(MAX_COST) {
        std::memset(l2_, 0, sizeof(l2_));
        std::memset(l1_, 0, sizeof(l1_));
    }

    XP_FORCEINLINE void clear() noexcept {
        for (int k : touched_) {
            buckets_[k].clear();
        }
        touched_.clear();
        std::memset(l2_, 0, sizeof(l2_));
        std::memset(l1_, 0, sizeof(l1_));
        count_ = 0;
        min_hint_ = MAX_COST;
    }

    XP_FORCEINLINE bool empty() const noexcept {
        return count_ == 0;
    }

    XP_FORCEINLINE size_t size() const noexcept {
        return count_;
    }

    XP_FORCEINLINE void push(int key, const T &val) noexcept {
        if (key < 0) key = 0;
        if (key >= MAX_COST) key = MAX_COST - 1;
        auto &b = buckets_[key];
        if (b.empty()) {
            touched_.push_back(key);
            const int w2 = key >> 6;
            const int b2 = key & 63;
            const uint64_t old_l2 = l2_[w2];
            l2_[w2] = old_l2 | (1ULL << b2);
            if (old_l2 == 0ULL) {
                l1_[w2 >> 6] |= (1ULL << (w2 & 63));
            }
        }
        b.push_back(val);
        ++count_;
        if (key < min_hint_) min_hint_ = key;
    }

    XP_FORCEINLINE int next_nonempty_key() noexcept {
        if (min_hint_ < MAX_COST && !buckets_[min_hint_].empty()) {
            return min_hint_;
        }
        if (min_hint_ + 1 < MAX_COST && !buckets_[min_hint_ + 1].empty()) {
            return ++min_hint_;
        }
        int w2 = min_hint_ >> 6;
        if (w2 < kL2Words) {
            uint64_t m2 = l2_[w2];
            if (m2 != 0ULL) {
                min_hint_ = (w2 << 6) + static_cast<int>(ctz64(m2));
                return min_hint_;
            }
            int w1 = w2 >> 6;
            uint64_t m1 = l1_[w1] & (~0ULL << (w2 & 63));
            if (m1 != 0ULL) {
                int nw2 = (w1 << 6) + static_cast<int>(ctz64(m1));
                min_hint_ = (nw2 << 6) + static_cast<int>(ctz64(l2_[nw2]));
                return min_hint_;
            }
            for (++w1; w1 < kL1Words; ++w1) {
                if (l1_[w1] != 0ULL) {
                    int nw2 = (w1 << 6) + static_cast<int>(ctz64(l1_[w1]));
                    min_hint_ = (nw2 << 6) + static_cast<int>(ctz64(l2_[nw2]));
                    return min_hint_;
                }
            }
        }
        return MAX_COST;
    }

    XP_FORCEINLINE T pop_min() noexcept {
        const int key = next_nonempty_key();
        auto &b = buckets_[key];
        T val = b.back();
        b.pop_back();
        --count_;
        if (b.empty()) {
            const int w2 = key >> 6;
            const int b2 = key & 63;
            l2_[w2] &= ~(1ULL << b2);
            if (l2_[w2] == 0ULL) {
                l1_[w2 >> 6] &= ~(1ULL << (w2 & 63));
            }
        }
        return val;
    }

private:
    alignas(XP_CACHE_LINE) uint64_t l1_[kL1Words];
    alignas(XP_CACHE_LINE) uint64_t l2_[kL2Words];
    std::vector<std::vector<T>> buckets_;
    std::vector<int> touched_;
    size_t count_;
    int min_hint_;
};

// ---------------------------------------------------------------------------
// 4. 8-Direction Octilinear Neighbor Cost & Heuristic Kernel (2x4-wide SIMD)
// ---------------------------------------------------------------------------
// Evaluates all 8 octilinear neighbors (dirs 0..7) branchlessly:
//   g_cost[d] = base_g + step[d] + bend_pen[d] + ortho_pen[d]
//             + hist[d] * occ_hist_en + lut_pen[d] + (busy[d] ? pressure : 0)
//             + ((soft[d] && !neck[d]) ? spread_cost : 0)
//   h_cost[d] = octile(nx[d], ny[d], gx, gy)  (+ extra_h_num / denom)
//   f_cost[d] = g_cost[d] + h_cost[d]
//   valid[d]  = (in_bounds[d] & !done[d] & (owner[d] == 0 | owner[d] == net_id)
//                & !(strict & busy[d] != 0))
struct alignas(XP_CACHE_LINE) XpOctiParams {
    int32_t base_g;
    int32_t cur_dir;        // 0..7 or 8 (no previous dir / via)
    int32_t layer_idx;      // iz
    int32_t goal_x;
    int32_t goal_y;
    int32_t net_id;
    int32_t strict;         // 0 or 1
    int32_t pressure;
    int32_t bend_cost;
    int32_t bend_90_pen;    // strict ? 650 : 85
    int32_t bend_acute_pen; // 400
    int32_t ortho_bias;
    int32_t spread_cost;
    int32_t h_extra_shift;  // 0 for strict, or use h_weight_num/den below
    int32_t min_x, max_x;   // inclusive bounds [MARGIN, W-MARGIN-1]
    int32_t min_y, max_y;   // inclusive bounds [MARGIN, H-MARGIN-1]
};

struct alignas(XP_CACHE_LINE) XpOctiNeighborIn {
    int32_t owner[8];
    int32_t busy[8];
    int32_t hist[8];
    int32_t soft[8];
    int32_t neck[8];
    int32_t lut_pen[8];   // void_pen + corridor_pen + inner_bonus + self_soft + out_soft
    int32_t done[8];      // 0 or 1
};

struct alignas(XP_CACHE_LINE) XpOctiNeighborOut {
    int32_t g[8];
    int32_t h[8];
    int32_t f[8];
    uint32_t valid_mask;  // bit d set iff direction d is traversable
};

XP_FORCEINLINE void xp_octilinear_eval8_scalar(
    int32_t ix, int32_t iy,
    const XpOctiParams &p,
    const XpOctiNeighborIn &in,
    XpOctiNeighborOut &out
) noexcept {
    static constexpr int32_t kDx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static constexpr int32_t kDy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    static constexpr int32_t kStep[8] = {10, 14, 10, 14, 10, 14, 10, 14};
    const bool has_dir = (p.cur_dir != 8);
    const int32_t ortho_diag = p.ortho_bias / 3;
    const int32_t even_layer = ((p.layer_idx & 1) == 0);
    uint32_t vmask = 0;

    for (int d = 0; d < 8; ++d) {
        const int32_t nx = ix + kDx[d];
        const int32_t ny = iy + kDy[d];
        const bool in_b = (nx >= p.min_x && nx <= p.max_x && ny >= p.min_y && ny <= p.max_y);
        const bool own_ok = (in.owner[d] == 0 || in.owner[d] == p.net_id);
        const bool busy_ok = !(p.strict && in.busy[d] != 0);
        const bool valid = in_b && (in.done[d] == 0) && own_ok && busy_ok;
        vmask |= (valid ? (1u << d) : 0u);

        int32_t cost = kStep[d];
        if (p.ortho_bias > 0) {
            if (d & 1) {
                cost += ortho_diag;
            } else if (even_layer) {
                if (d == 2 || d == 6) cost += p.ortho_bias;
            } else {
                if (d == 0 || d == 4) cost += p.ortho_bias;
            }
        }
        cost += in.lut_pen[d];
        if (has_dir && d != p.cur_dir) {
            int32_t dif = std::abs(p.cur_dir - d);
            if (dif > 2 && dif < 6) cost += p.bend_acute_pen;
            cost += p.bend_cost + ((dif == 2 || dif == 6) ? p.bend_90_pen : 0);
        }
        if (in.busy[d] != 0) cost += p.pressure;
        if (p.strict == 0) cost += in.hist[d];
        if (in.soft[d] != 0 && in.neck[d] == 0) cost += p.spread_cost;

        const int32_t adx = std::abs(nx - p.goal_x);
        const int32_t ady = std::abs(ny - p.goal_y);
        const int32_t h = 10 * std::max(adx, ady) + 4 * std::min(adx, ady);

        const int32_t g = p.base_g + cost;
        out.g[d] = g;
        out.h[d] = h;
        out.f[d] = g + h;
    }
    out.valid_mask = vmask;
}

XP_FORCEINLINE void xp_octilinear_eval8_simd(
    int32_t ix, int32_t iy,
    const XpOctiParams &p,
    const XpOctiNeighborIn &in,
    XpOctiNeighborOut &out
) noexcept {
#if XP_SIMD_NEON
    alignas(16) static constexpr int32_t kDx[8]   = {1, 1, 0, -1, -1, -1, 0, 1};
    alignas(16) static constexpr int32_t kDy[8]   = {0, 1, 1, 1, 0, -1, -1, -1};
    alignas(16) static constexpr int32_t kStep[8] = {10, 14, 10, 14, 10, 14, 10, 14};
    alignas(16) static constexpr int32_t kDir[8]  = {0, 1, 2, 3, 4, 5, 6, 7};
    alignas(16) static constexpr int32_t kOrthoEven[8] = {0, 0, 1, 0, 0, 0, 1, 0};
    alignas(16) static constexpr int32_t kOrthoOdd[8]  = {1, 0, 0, 0, 1, 0, 0, 0};
    alignas(16) static constexpr int32_t kDiag[8]      = {0, 1, 0, 1, 0, 1, 0, 1};
    alignas(16) static constexpr uint32_t kBit0[4]     = {1u, 2u, 4u, 8u};
    alignas(16) static constexpr uint32_t kBit1[4]     = {16u, 32u, 64u, 128u};

    const int32x4_t v_ix = vdupq_n_s32(ix);
    const int32x4_t v_iy = vdupq_n_s32(iy);
    const int32x4_t v_gx = vdupq_n_s32(p.goal_x);
    const int32x4_t v_gy = vdupq_n_s32(p.goal_y);
    const int32x4_t v_base_g = vdupq_n_s32(p.base_g);
    const int32x4_t v_net = vdupq_n_s32(p.net_id);
    const int32x4_t v_zero = vdupq_n_s32(0);
    const int32x4_t v_two = vdupq_n_s32(2);
    const int32x4_t v_six = vdupq_n_s32(6);
    const int32x4_t v_ten = vdupq_n_s32(10);
    const int32x4_t v_four = vdupq_n_s32(4);
    const int32x4_t v_minx = vdupq_n_s32(p.min_x);
    const int32x4_t v_maxx = vdupq_n_s32(p.max_x);
    const int32x4_t v_miny = vdupq_n_s32(p.min_y);
    const int32x4_t v_maxy = vdupq_n_s32(p.max_y);
    const int32x4_t v_cur_dir = vdupq_n_s32(p.cur_dir);
    const uint32x4_t v_has_dir = vdupq_n_u32(p.cur_dir != 8 ? 0xFFFFFFFFu : 0u);
    const uint32x4_t v_strict_m = vdupq_n_u32(p.strict != 0 ? 0xFFFFFFFFu : 0u);
    const int32x4_t v_pressure = vdupq_n_s32(p.pressure);
    const int32x4_t v_bend = vdupq_n_s32(p.bend_cost);
    const int32x4_t v_bend90 = vdupq_n_s32(p.bend_90_pen);
    const int32x4_t v_bendac = vdupq_n_s32(p.bend_acute_pen);
    const int32x4_t v_spread = vdupq_n_s32(p.spread_cost);
    const int32x4_t v_obias = vdupq_n_s32(p.ortho_bias > 0 ? p.ortho_bias : 0);
    const int32x4_t v_odiag = vdupq_n_s32(p.ortho_bias > 0 ? (p.ortho_bias / 3) : 0);
    const int32_t *ortho_tab = ((p.layer_idx & 1) == 0) ? kOrthoEven : kOrthoOdd;
    const uint32x4_t v_hist_mask = vdupq_n_u32(p.strict == 0 ? 0xFFFFFFFFu : 0u);

    uint32_t vmask = 0u;
    for (int half = 0; half < 2; ++half) {
        const int off = half * 4;
        const int32x4_t v_nx = vaddq_s32(v_ix, vld1q_s32(kDx + off));
        const int32x4_t v_ny = vaddq_s32(v_iy, vld1q_s32(kDy + off));
        const int32x4_t v_step = vld1q_s32(kStep + off);
        const int32x4_t v_dir = vld1q_s32(kDir + off);
        const int32x4_t v_own = vld1q_s32(in.owner + off);
        const int32x4_t v_busy = vld1q_s32(in.busy + off);
        const int32x4_t v_hist = vld1q_s32(in.hist + off);
        const int32x4_t v_soft = vld1q_s32(in.soft + off);
        const int32x4_t v_neck = vld1q_s32(in.neck + off);
        const int32x4_t v_lut = vld1q_s32(in.lut_pen + off);
        const int32x4_t v_done = vld1q_s32(in.done + off);

        // Validity mask (completely branchless)
        uint32x4_t ok = vandq_u32(
            vandq_u32(vcgeq_s32(v_nx, v_minx), vcleq_s32(v_nx, v_maxx)),
            vandq_u32(vcgeq_s32(v_ny, v_miny), vcleq_s32(v_ny, v_maxy)));
        ok = vandq_u32(ok, vceqq_s32(v_done, v_zero));
        ok = vandq_u32(ok, vorrq_u32(vceqq_s32(v_own, v_zero), vceqq_s32(v_own, v_net)));
        const uint32x4_t busy_nz = vmvnq_u32(vceqq_s32(v_busy, v_zero));
        ok = vandq_u32(ok, vmvnq_u32(vandq_u32(v_strict_m, busy_nz)));

        const uint32x4_t bits = vld1q_u32(half == 0 ? kBit0 : kBit1);
        vmask |= vaddvq_u32(vandq_u32(ok, bits));

        // Ortho bias
        const uint32x4_t m_diag = vmvnq_u32(vceqq_s32(vld1q_s32(kDiag + off), v_zero));
        const uint32x4_t m_ortho = vmvnq_u32(vceqq_s32(vld1q_s32(ortho_tab + off), v_zero));
        const int32x4_t ortho_add = vreinterpretq_s32_u32(
            vbslq_u32(m_diag, vreinterpretq_u32_s32(v_odiag),
                      vbslq_u32(m_ortho, vreinterpretq_u32_s32(v_obias), vdupq_n_u32(0))));

        // Bend penalty (branchless)
        const uint32x4_t m_turn = vandq_u32(v_has_dir, vmvnq_u32(vceqq_s32(v_dir, v_cur_dir)));
        const int32x4_t dif = vabdq_s32(v_cur_dir, v_dir);
        const uint32x4_t m_acute = vandq_u32(vcgtq_s32(dif, v_two), vcltq_s32(dif, v_six));
        const uint32x4_t m_90 = vorrq_u32(vceqq_s32(dif, v_two), vceqq_s32(dif, v_six));
        int32x4_t bend_tot = v_bend;
        bend_tot = vaddq_s32(bend_tot, vreinterpretq_s32_u32(
            vandq_u32(m_acute, vreinterpretq_u32_s32(v_bendac))));
        bend_tot = vaddq_s32(bend_tot, vreinterpretq_s32_u32(
            vandq_u32(m_90, vreinterpretq_u32_s32(v_bend90))));
        bend_tot = vreinterpretq_s32_u32(vandq_u32(m_turn, vreinterpretq_u32_s32(bend_tot)));

        // Occupancy, history, and spread penalties
        const int32x4_t press_add = vreinterpretq_s32_u32(
            vandq_u32(busy_nz, vreinterpretq_u32_s32(v_pressure)));
        const int32x4_t hist_add = vreinterpretq_s32_u32(
            vandq_u32(v_hist_mask, vreinterpretq_u32_s32(v_hist)));
        const uint32x4_t m_spread = vandq_u32(
            vmvnq_u32(vceqq_s32(v_soft, v_zero)),
            vceqq_s32(v_neck, v_zero));
        const int32x4_t spread_add = vreinterpretq_s32_u32(
            vandq_u32(m_spread, vreinterpretq_u32_s32(v_spread)));

        int32x4_t cost = vaddq_s32(v_step, ortho_add);
        cost = vaddq_s32(cost, v_lut);
        cost = vaddq_s32(cost, bend_tot);
        cost = vaddq_s32(cost, press_add);
        cost = vaddq_s32(cost, hist_add);
        cost = vaddq_s32(cost, spread_add);

        // Octile heuristic
        const int32x4_t adx = vabdq_s32(v_nx, v_gx);
        const int32x4_t ady = vabdq_s32(v_ny, v_gy);
        const int32x4_t h = vmlaq_s32(vmulq_s32(vmaxq_s32(adx, ady), v_ten),
                                      vminq_s32(adx, ady), v_four);
        const int32x4_t g = vaddq_s32(v_base_g, cost);
        const int32x4_t f = vaddq_s32(g, h);

        vst1q_s32(out.g + off, g);
        vst1q_s32(out.h + off, h);
        vst1q_s32(out.f + off, f);
    }
    out.valid_mask = vmask;
#elif XP_SIMD_AVX2
    alignas(32) static constexpr int32_t kDx[8]   = {1, 1, 0, -1, -1, -1, 0, 1};
    alignas(32) static constexpr int32_t kDy[8]   = {0, 1, 1, 1, 0, -1, -1, -1};
    alignas(32) static constexpr int32_t kStep[8] = {10, 14, 10, 14, 10, 14, 10, 14};
    alignas(32) static constexpr int32_t kDir[8]  = {0, 1, 2, 3, 4, 5, 6, 7};
    alignas(32) static constexpr int32_t kOrthoEven[8] = {0, 0, 1, 0, 0, 0, 1, 0};
    alignas(32) static constexpr int32_t kOrthoOdd[8]  = {1, 0, 0, 0, 1, 0, 0, 0};
    alignas(32) static constexpr int32_t kDiag[8]      = {0, 1, 0, 1, 0, 1, 0, 1};

    const __m256i v_nx = _mm256_add_epi32(_mm256_set1_epi32(ix), _mm256_load_si256(reinterpret_cast<const __m256i *>(kDx)));
    const __m256i v_ny = _mm256_add_epi32(_mm256_set1_epi32(iy), _mm256_load_si256(reinterpret_cast<const __m256i *>(kDy)));
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_own = _mm256_load_si256(reinterpret_cast<const __m256i *>(in.owner));
    const __m256i v_busy = _mm256_load_si256(reinterpret_cast<const __m256i *>(in.busy));
    const __m256i v_hist = _mm256_load_si256(reinterpret_cast<const __m256i *>(in.hist));
    const __m256i v_soft = _mm256_load_si256(reinterpret_cast<const __m256i *>(in.soft));
    const __m256i v_neck = _mm256_load_si256(reinterpret_cast<const __m256i *>(in.neck));
    const __m256i v_lut = _mm256_load_si256(reinterpret_cast<const __m256i *>(in.lut_pen));
    const __m256i v_done = _mm256_load_si256(reinterpret_cast<const __m256i *>(in.done));

    __m256i ok = _mm256_and_si256(
        _mm256_and_si256(_mm256_cmpgt_epi32(v_nx, _mm256_set1_epi32(p.min_x - 1)),
                         _mm256_cmpgt_epi32(_mm256_set1_epi32(p.max_x + 1), v_nx)),
        _mm256_and_si256(_mm256_cmpgt_epi32(v_ny, _mm256_set1_epi32(p.min_y - 1)),
                         _mm256_cmpgt_epi32(_mm256_set1_epi32(p.max_y + 1), v_ny)));
    ok = _mm256_and_si256(ok, _mm256_cmpeq_epi32(v_done, v_zero));
    ok = _mm256_and_si256(ok, _mm256_or_si256(_mm256_cmpeq_epi32(v_own, v_zero),
                                              _mm256_cmpeq_epi32(v_own, _mm256_set1_epi32(p.net_id))));
    const __m256i busy_nz = _mm256_xor_si256(_mm256_cmpeq_epi32(v_busy, v_zero), _mm256_set1_epi32(-1));
    const __m256i v_strict = _mm256_set1_epi32(p.strict != 0 ? -1 : 0);
    ok = _mm256_andnot_si256(_mm256_and_si256(v_strict, busy_nz), ok);
    out.valid_mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(ok)));

    const __m256i v_obias = _mm256_set1_epi32(p.ortho_bias > 0 ? p.ortho_bias : 0);
    const __m256i v_odiag = _mm256_set1_epi32(p.ortho_bias > 0 ? (p.ortho_bias / 3) : 0);
    const int32_t *ortho_tab = ((p.layer_idx & 1) == 0) ? kOrthoEven : kOrthoOdd;
    const __m256i m_diag = _mm256_cmpgt_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(kDiag)), v_zero);
    const __m256i m_ortho = _mm256_cmpgt_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(ortho_tab)), v_zero);
    const __m256i ortho_add = _mm256_blendv_epi8(_mm256_and_si256(m_ortho, v_obias), v_odiag, m_diag);

    const __m256i v_cur = _mm256_set1_epi32(p.cur_dir);
    const __m256i v_dir = _mm256_load_si256(reinterpret_cast<const __m256i *>(kDir));
    const __m256i m_has = _mm256_set1_epi32(p.cur_dir != 8 ? -1 : 0);
    const __m256i m_turn = _mm256_andnot_si256(_mm256_cmpeq_epi32(v_dir, v_cur), m_has);
    const __m256i dif = _mm256_abs_epi32(_mm256_sub_epi32(v_cur, v_dir));
    const __m256i m_acute = _mm256_and_si256(_mm256_cmpgt_epi32(dif, _mm256_set1_epi32(2)),
                                             _mm256_cmpgt_epi32(_mm256_set1_epi32(6), dif));
    const __m256i m_90 = _mm256_or_si256(_mm256_cmpeq_epi32(dif, _mm256_set1_epi32(2)),
                                         _mm256_cmpeq_epi32(dif, _mm256_set1_epi32(6)));
    __m256i bend_tot = _mm256_add_epi32(_mm256_set1_epi32(p.bend_cost),
        _mm256_add_epi32(_mm256_and_si256(m_acute, _mm256_set1_epi32(p.bend_acute_pen)),
                         _mm256_and_si256(m_90, _mm256_set1_epi32(p.bend_90_pen))));
    bend_tot = _mm256_and_si256(m_turn, bend_tot);

    const __m256i press_add = _mm256_and_si256(busy_nz, _mm256_set1_epi32(p.pressure));
    const __m256i hist_add = _mm256_and_si256(_mm256_set1_epi32(p.strict == 0 ? -1 : 0), v_hist);
    const __m256i m_spread = _mm256_andnot_si256(_mm256_cmpeq_epi32(v_soft, v_zero),
                                                 _mm256_cmpeq_epi32(v_neck, v_zero));
    const __m256i spread_add = _mm256_and_si256(m_spread, _mm256_set1_epi32(p.spread_cost));

    __m256i cost = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(kStep)), ortho_add);
    cost = _mm256_add_epi32(cost, v_lut);
    cost = _mm256_add_epi32(cost, bend_tot);
    cost = _mm256_add_epi32(cost, press_add);
    cost = _mm256_add_epi32(cost, hist_add);
    cost = _mm256_add_epi32(cost, spread_add);

    const __m256i adx = _mm256_abs_epi32(_mm256_sub_epi32(v_nx, _mm256_set1_epi32(p.goal_x)));
    const __m256i ady = _mm256_abs_epi32(_mm256_sub_epi32(v_ny, _mm256_set1_epi32(p.goal_y)));
    const __m256i h = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_max_epi32(adx, ady), _mm256_set1_epi32(10)),
                                       _mm256_mullo_epi32(_mm256_min_epi32(adx, ady), _mm256_set1_epi32(4)));
    const __m256i g = _mm256_add_epi32(_mm256_set1_epi32(p.base_g), cost);
    const __m256i f = _mm256_add_epi32(g, h);

    _mm256_store_si256(reinterpret_cast<__m256i *>(out.g), g);
    _mm256_store_si256(reinterpret_cast<__m256i *>(out.h), h);
    _mm256_store_si256(reinterpret_cast<__m256i *>(out.f), f);
#else
    xp_octilinear_eval8_scalar(ix, iy, p, in, out);
#endif
}

// ---------------------------------------------------------------------------
// 5. Batch Point-Segment & Segment-Segment Squared-Distance Kernel (FMA SIMD)
// ---------------------------------------------------------------------------
// Computes exact squared distance from a query point (px, py) to N segments in SoA layout.
inline void xp_batch_point_seg_dist2_scalar(
    float px, float py,
    const float *XP_RESTRICT ax, const float *XP_RESTRICT ay,
    const float *XP_RESTRICT bx, const float *XP_RESTRICT by,
    float *XP_RESTRICT out_d2,
    size_t n
) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const float vx = bx[i] - ax[i];
        const float vy = by[i] - ay[i];
        const float wx = px - ax[i];
        const float wy = py - ay[i];
        const float vv = vx * vx + vy * vy;
        const float dot = wx * vx + wy * vy;
        float t = (vv > 1e-18f) ? (dot / vv) : 0.0f;
        t = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
        const float dx = wx - t * vx;
        const float dy = wy - t * vy;
        out_d2[i] = dx * dx + dy * dy;
    }
}

inline void xp_batch_point_seg_dist2_f32(
    float px, float py,
    const float *XP_RESTRICT ax, const float *XP_RESTRICT ay,
    const float *XP_RESTRICT bx, const float *XP_RESTRICT by,
    float *XP_RESTRICT out_d2,
    size_t n
) noexcept {
#if XP_SIMD_NEON
    const float32x4_t v_px = vdupq_n_f32(px);
    const float32x4_t v_py = vdupq_n_f32(py);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_eps = vdupq_n_f32(1e-18f);

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v_ax = vld1q_f32(ax + i);
        const float32x4_t v_ay = vld1q_f32(ay + i);
        const float32x4_t v_bx = vld1q_f32(bx + i);
        const float32x4_t v_by = vld1q_f32(by + i);

        const float32x4_t vx = vsubq_f32(v_bx, v_ax);
        const float32x4_t vy = vsubq_f32(v_by, v_ay);
        const float32x4_t wx = vsubq_f32(v_px, v_ax);
        const float32x4_t wy = vsubq_f32(v_py, v_ay);

        const float32x4_t vv = vfmaq_f32(vmulq_f32(vx, vx), vy, vy);
        const float32x4_t dot = vfmaq_f32(vmulq_f32(wx, vx), wy, vy);
        const float32x4_t vv_safe = vmaxq_f32(vv, v_eps);
        float32x4_t t = vdivq_f32(dot, vv_safe);
        t = vminq_f32(vmaxq_f32(t, v_zero), v_one);
        t = vbslq_f32(vcgtq_f32(vv, v_eps), t, v_zero);

        const float32x4_t dx = vfmsq_f32(wx, t, vx);
        const float32x4_t dy = vfmsq_f32(wy, t, vy);
        const float32x4_t d2 = vfmaq_f32(vmulq_f32(dx, dx), dy, dy);
        vst1q_f32(out_d2 + i, d2);
    }
    if (i < n) {
        xp_batch_point_seg_dist2_scalar(px, py, ax + i, ay + i, bx + i, by + i, out_d2 + i, n - i);
    }
#elif XP_SIMD_AVX2
    const __m256 v_px = _mm256_set1_ps(px);
    const __m256 v_py = _mm256_set1_ps(py);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_eps = _mm256_set1_ps(1e-18f);

    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v_ax = _mm256_loadu_ps(ax + i);
        const __m256 v_ay = _mm256_loadu_ps(ay + i);
        const __m256 v_bx = _mm256_loadu_ps(bx + i);
        const __m256 v_by = _mm256_loadu_ps(by + i);

        const __m256 vx = _mm256_sub_ps(v_bx, v_ax);
        const __m256 vy = _mm256_sub_ps(v_by, v_ay);
        const __m256 wx = _mm256_sub_ps(v_px, v_ax);
        const __m256 wy = _mm256_sub_ps(v_py, v_ay);

        const __m256 vv = _mm256_fmadd_ps(vy, vy, _mm256_mul_ps(vx, vx));
        const __m256 dot = _mm256_fmadd_ps(wy, vy, _mm256_mul_ps(wx, vx));
        const __m256 vv_safe = _mm256_max_ps(vv, v_eps);
        __m256 t = _mm256_div_ps(dot, vv_safe);
        t = _mm256_min_ps(_mm256_max_ps(t, v_zero), v_one);
        t = _mm256_blendv_ps(v_zero, t, _mm256_cmp_ps(vv, v_eps, _CMP_GT_OQ));

        const __m256 dx = _mm256_fnmadd_ps(t, vx, wx);
        const __m256 dy = _mm256_fnmadd_ps(t, vy, wy);
        const __m256 d2 = _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx));
        _mm256_storeu_ps(out_d2 + i, d2);
    }
    if (i < n) {
        xp_batch_point_seg_dist2_scalar(px, py, ax + i, ay + i, bx + i, by + i, out_d2 + i, n - i);
    }
#else
    xp_batch_point_seg_dist2_scalar(px, py, ax, ay, bx, by, out_d2, n);
#endif
}

// Segment-segment squared distance (exact, branchless clamped projection + endpoint fallback).
// Note: omits explicit crossing check only when caller wants fast clearance distance;
// here we include exact orientation/crossing test so intersecting segments return 0.0f.
XP_FORCEINLINE float xp_seg_seg_dist2_one_scalar(
    float ax, float ay, float bx, float by,
    float cx, float cy, float dx, float dy
) noexcept {
    const float r_x = bx - ax, r_y = by - ay;
    const float s_x = dx - cx, s_y = dy - cy;
    const float w_x = cx - ax, w_y = cy - ay;
    const float rr = r_x * r_x + r_y * r_y;
    const float ss = s_x * s_x + s_y * s_y;
    const float denom = r_x * s_y - r_y * s_x;
    if (std::fabs(denom) > 1e-12f) {
        const float u = (w_x * s_y - w_y * s_x) / denom;
        const float v = (w_x * r_y - w_y * r_x) / denom;
        if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f) {
            return 0.0f;
        }
    }
    // Otherwise min of 4 point-to-segment squared distances
    auto pt2 = [](float px, float py, float x0, float y0, float ux, float uy, float uu) -> float {
        const float qx = px - x0, qy = py - y0;
        float t = (uu > 1e-18f) ? ((qx * ux + qy * uy) / uu) : 0.0f;
        t = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
        const float ex = qx - t * ux, ey = qy - t * uy;
        return ex * ex + ey * ey;
    };
    const float d0 = pt2(ax, ay, cx, cy, s_x, s_y, ss);
    const float d1 = pt2(bx, by, cx, cy, s_x, s_y, ss);
    const float d2 = pt2(cx, cy, ax, ay, r_x, r_y, rr);
    const float d3 = pt2(dx, dy, ax, ay, r_x, r_y, rr);
    return std::min(std::min(d0, d1), std::min(d2, d3));
}

inline void xp_batch_seg_seg_dist2_scalar(
    float ax, float ay, float bx, float by,
    const float *XP_RESTRICT cx, const float *XP_RESTRICT cy,
    const float *XP_RESTRICT dx, const float *XP_RESTRICT dy,
    float *XP_RESTRICT out_d2,
    size_t n
) noexcept {
    for (size_t i = 0; i < n; ++i) {
        out_d2[i] = xp_seg_seg_dist2_one_scalar(ax, ay, bx, by, cx[i], cy[i], dx[i], dy[i]);
    }
}

inline void xp_batch_seg_seg_dist2_f32(
    float ax, float ay, float bx, float by,
    const float *XP_RESTRICT cx, const float *XP_RESTRICT cy,
    const float *XP_RESTRICT dx, const float *XP_RESTRICT dy,
    float *XP_RESTRICT out_d2,
    size_t n
) noexcept {
#if XP_SIMD_NEON
    const float32x4_t v_ax = vdupq_n_f32(ax);
    const float32x4_t v_ay = vdupq_n_f32(ay);
    const float32x4_t v_bx = vdupq_n_f32(bx);
    const float32x4_t v_by = vdupq_n_f32(by);
    const float32x4_t v_rx = vdupq_n_f32(bx - ax);
    const float32x4_t v_ry = vdupq_n_f32(by - ay);
    const float32x4_t v_rr = vdupq_n_f32((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_eps = vdupq_n_f32(1e-18f);
    const float32x4_t v_de = vdupq_n_f32(1e-12f);
    const float32x4_t v_rr_safe = vmaxq_f32(v_rr, v_eps);
    const uint32x4_t v_rr_ok = vcgtq_f32(v_rr, v_eps);

    auto pt2_neon = [&](float32x4_t px, float32x4_t py,
                        float32x4_t x0, float32x4_t y0,
                        float32x4_t ux, float32x4_t uy,
                        float32x4_t uu_safe, uint32x4_t uu_ok) -> float32x4_t {
        const float32x4_t qx = vsubq_f32(px, x0);
        const float32x4_t qy = vsubq_f32(py, y0);
        const float32x4_t dot = vfmaq_f32(vmulq_f32(qx, ux), qy, uy);
        float32x4_t t = vdivq_f32(dot, uu_safe);
        t = vminq_f32(vmaxq_f32(t, v_zero), v_one);
        t = vbslq_f32(uu_ok, t, v_zero);
        const float32x4_t ex = vfmsq_f32(qx, t, ux);
        const float32x4_t ey = vfmsq_f32(qy, t, uy);
        return vfmaq_f32(vmulq_f32(ex, ex), ey, ey);
    };

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v_cx = vld1q_f32(cx + i);
        const float32x4_t v_cy = vld1q_f32(cy + i);
        const float32x4_t v_dx = vld1q_f32(dx + i);
        const float32x4_t v_dy = vld1q_f32(dy + i);

        const float32x4_t sx = vsubq_f32(v_dx, v_cx);
        const float32x4_t sy = vsubq_f32(v_dy, v_cy);
        const float32x4_t wx = vsubq_f32(v_cx, v_ax);
        const float32x4_t wy = vsubq_f32(v_cy, v_ay);
        const float32x4_t ss = vfmaq_f32(vmulq_f32(sx, sx), sy, sy);
        const float32x4_t ss_safe = vmaxq_f32(ss, v_eps);
        const uint32x4_t ss_ok = vcgtq_f32(ss, v_eps);

        // 4 point-to-segment squared distances (branchless)
        const float32x4_t d0 = pt2_neon(v_ax, v_ay, v_cx, v_cy, sx, sy, ss_safe, ss_ok);
        const float32x4_t d1 = pt2_neon(v_bx, v_by, v_cx, v_cy, sx, sy, ss_safe, ss_ok);
        const float32x4_t d2 = pt2_neon(v_cx, v_cy, v_ax, v_ay, v_rx, v_ry, v_rr_safe, v_rr_ok);
        const float32x4_t d3 = pt2_neon(v_dx, v_dy, v_ax, v_ay, v_rx, v_ry, v_rr_safe, v_rr_ok);
        float32x4_t dmin = vminq_f32(vminq_f32(d0, d1), vminq_f32(d2, d3));

        // Exact intersection test (branchless mask)
        const float32x4_t denom = vfmsq_f32(vmulq_f32(v_rx, sy), v_ry, sx);
        const uint32x4_t non_par = vcgtq_f32(vabsq_f32(denom), v_de);
        const float32x4_t inv_den = vbslq_f32(
            non_par, vdivq_f32(v_one, vbslq_f32(non_par, denom, v_one)), v_zero);
        const float32x4_t u = vmulq_f32(vfmsq_f32(vmulq_f32(wx, sy), wy, sx), inv_den);
        const float32x4_t v = vmulq_f32(vfmsq_f32(vmulq_f32(wx, v_ry), wy, v_rx), inv_den);
        const uint32x4_t hit = vandq_u32(
            non_par,
            vandq_u32(vandq_u32(vcgeq_f32(u, v_zero), vcleq_f32(u, v_one)),
                      vandq_u32(vcgeq_f32(v, v_zero), vcleq_f32(v, v_one))));
        dmin = vbslq_f32(hit, v_zero, dmin);
        vst1q_f32(out_d2 + i, dmin);
    }
    if (i < n) {
        xp_batch_seg_seg_dist2_scalar(ax, ay, bx, by, cx + i, cy + i, dx + i, dy + i, out_d2 + i, n - i);
    }
#elif XP_SIMD_AVX2
    const __m256 v_ax = _mm256_set1_ps(ax);
    const __m256 v_ay = _mm256_set1_ps(ay);
    const __m256 v_bx = _mm256_set1_ps(bx);
    const __m256 v_by = _mm256_set1_ps(by);
    const __m256 v_rx = _mm256_set1_ps(bx - ax);
    const __m256 v_ry = _mm256_set1_ps(by - ay);
    const __m256 v_rr = _mm256_set1_ps((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_eps = _mm256_set1_ps(1e-18f);
    const __m256 v_de = _mm256_set1_ps(1e-12f);
    const __m256 v_sign = _mm256_set1_ps(-0.0f);
    const __m256 v_rr_safe = _mm256_max_ps(v_rr, v_eps);
    const __m256 v_rr_ok = _mm256_cmp_ps(v_rr, v_eps, _CMP_GT_OQ);

    auto pt2_avx = [&](__m256 px, __m256 py, __m256 x0, __m256 y0,
                       __m256 ux, __m256 uy, __m256 uu_safe, __m256 uu_ok) -> __m256 {
        const __m256 qx = _mm256_sub_ps(px, x0);
        const __m256 qy = _mm256_sub_ps(py, y0);
        const __m256 dot = _mm256_fmadd_ps(qy, uy, _mm256_mul_ps(qx, ux));
        __m256 t = _mm256_div_ps(dot, uu_safe);
        t = _mm256_min_ps(_mm256_max_ps(t, v_zero), v_one);
        t = _mm256_blendv_ps(v_zero, t, uu_ok);
        const __m256 ex = _mm256_fnmadd_ps(t, ux, qx);
        const __m256 ey = _mm256_fnmadd_ps(t, uy, qy);
        return _mm256_fmadd_ps(ey, ey, _mm256_mul_ps(ex, ex));
    };

    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v_cx = _mm256_loadu_ps(cx + i);
        const __m256 v_cy = _mm256_loadu_ps(cy + i);
        const __m256 v_dx = _mm256_loadu_ps(dx + i);
        const __m256 v_dy = _mm256_loadu_ps(dy + i);

        const __m256 sx = _mm256_sub_ps(v_dx, v_cx);
        const __m256 sy = _mm256_sub_ps(v_dy, v_cy);
        const __m256 wx = _mm256_sub_ps(v_cx, v_ax);
        const __m256 wy = _mm256_sub_ps(v_cy, v_ay);
        const __m256 ss = _mm256_fmadd_ps(sy, sy, _mm256_mul_ps(sx, sx));
        const __m256 ss_safe = _mm256_max_ps(ss, v_eps);
        const __m256 ss_ok = _mm256_cmp_ps(ss, v_eps, _CMP_GT_OQ);

        const __m256 d0 = pt2_avx(v_ax, v_ay, v_cx, v_cy, sx, sy, ss_safe, ss_ok);
        const __m256 d1 = pt2_avx(v_bx, v_by, v_cx, v_cy, sx, sy, ss_safe, ss_ok);
        const __m256 d2 = pt2_avx(v_cx, v_cy, v_ax, v_ay, v_rx, v_ry, v_rr_safe, v_rr_ok);
        const __m256 d3 = pt2_avx(v_dx, v_dy, v_ax, v_ay, v_rx, v_ry, v_rr_safe, v_rr_ok);
        __m256 dmin = _mm256_min_ps(_mm256_min_ps(d0, d1), _mm256_min_ps(d2, d3));

        const __m256 denom = _mm256_fmsub_ps(v_rx, sy, _mm256_mul_ps(v_ry, sx));
        const __m256 abs_d = _mm256_andnot_ps(v_sign, denom);
        const __m256 non_par = _mm256_cmp_ps(abs_d, v_de, _CMP_GT_OQ);
        const __m256 safe_den = _mm256_blendv_ps(v_one, denom, non_par);
        const __m256 u = _mm256_div_ps(_mm256_fmsub_ps(wx, sy, _mm256_mul_ps(wy, sx)), safe_den);
        const __m256 v = _mm256_div_ps(_mm256_fmsub_ps(wx, v_ry, _mm256_mul_ps(wy, v_rx)), safe_den);
        const __m256 hit = _mm256_and_ps(
            non_par,
            _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(u, v_zero, _CMP_GE_OQ),
                                        _mm256_cmp_ps(u, v_one, _CMP_LE_OQ)),
                          _mm256_and_ps(_mm256_cmp_ps(v, v_zero, _CMP_GE_OQ),
                                        _mm256_cmp_ps(v, v_one, _CMP_LE_OQ))));
        dmin = _mm256_blendv_ps(dmin, v_zero, hit);
        _mm256_storeu_ps(out_d2 + i, dmin);
    }
    if (i < n) {
        xp_batch_seg_seg_dist2_scalar(ax, ay, bx, by, cx + i, cy + i, dx + i, dy + i, out_d2 + i, n - i);
    }
#else
    xp_batch_seg_seg_dist2_scalar(ax, ay, bx, by, cx, cy, dx, dy, out_d2, n);
#endif
}

// Coupled-length extraction helper matching em_solver.py `_extract_parallel_overlaps`.
// Computes overlap length (ov) and edge-to-edge gap against N candidate segments in SoA layout.
inline void xp_batch_parallel_overlap_f32(
    float ax, float ay, float ux, float uy, float len_a, float wa,
    const float *XP_RESTRICT bx, const float *XP_RESTRICT by,
    const float *XP_RESTRICT vx, const float *XP_RESTRICT vy,
    const float *XP_RESTRICT len_b, const float *XP_RESTRICT wb,
    float cos_thresh, float min_overlap, float max_gap,
    float *XP_RESTRICT out_ov, float *XP_RESTRICT out_gap,
    size_t n
) noexcept {
    const float nx = -uy, ny = ux;
#if XP_SIMD_NEON
    const float32x4_t v_ax = vdupq_n_f32(ax);
    const float32x4_t v_ay = vdupq_n_f32(ay);
    const float32x4_t v_ux = vdupq_n_f32(ux);
    const float32x4_t v_uy = vdupq_n_f32(uy);
    const float32x4_t v_nx = vdupq_n_f32(nx);
    const float32x4_t v_ny = vdupq_n_f32(ny);
    const float32x4_t v_la = vdupq_n_f32(len_a);
    const float32x4_t v_wa = vdupq_n_f32(wa);
    const float32x4_t v_cos = vdupq_n_f32(cos_thresh);
    const float32x4_t v_minov = vdupq_n_f32(min_overlap);
    const float32x4_t v_maxg = vdupq_n_f32(max_gap);
    const float32x4_t v_gmin = vdupq_n_f32(0.005f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_half = vdupq_n_f32(0.5f);
    const float32x4_t v_eps = vdupq_n_f32(1e-9f);

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v_bx = vld1q_f32(bx + i);
        const float32x4_t v_by = vld1q_f32(by + i);
        const float32x4_t v_vx = vld1q_f32(vx + i);
        const float32x4_t v_vy = vld1q_f32(vy + i);
        const float32x4_t v_lb = vld1q_f32(len_b + i);
        const float32x4_t v_wb = vld1q_f32(wb + i);

        const float32x4_t align = vabsq_f32(vfmaq_f32(vmulq_f32(v_ux, v_vx), v_uy, v_vy));
        const float32x4_t rx0 = vsubq_f32(v_bx, v_ax);
        const float32x4_t ry0 = vsubq_f32(v_by, v_ay);
        const float32x4_t rx1 = vfmaq_f32(rx0, v_vx, v_lb);
        const float32x4_t ry1 = vfmaq_f32(ry0, v_vy, v_lb);

        const float32x4_t tb0 = vfmaq_f32(vmulq_f32(rx0, v_ux), ry0, v_uy);
        const float32x4_t tb1 = vfmaq_f32(vmulq_f32(rx1, v_ux), ry1, v_uy);
        const float32x4_t lo = vmaxq_f32(v_zero, vminq_f32(tb0, tb1));
        const float32x4_t hi = vminq_f32(v_la, vmaxq_f32(tb0, tb1));
        const float32x4_t ov = vsubq_f32(hi, lo);

        const float32x4_t d0 = vfmaq_f32(vmulq_f32(rx0, v_nx), ry0, v_ny);
        const float32x4_t d1 = vfmaq_f32(vmulq_f32(rx1, v_nx), ry1, v_ny);
        const float32x4_t tmid = vmulq_f32(vaddq_f32(lo, hi), v_half);
        const float32x4_t dt = vsubq_f32(tb1, tb0);
        const uint32x4_t dt_ok = vcgtq_f32(vabsq_f32(dt), v_eps);
        const float32x4_t alpha = vdivq_f32(vsubq_f32(tmid, tb0), vbslq_f32(dt_ok, dt, vdupq_n_f32(1.0f)));
        const float32x4_t d_interp = vfmaq_f32(d0, alpha, vsubq_f32(d1, d0));
        const float32x4_t d_avg = vmulq_f32(vaddq_f32(d0, d1), v_half);
        const float32x4_t d_mid = vbslq_f32(dt_ok, d_interp, d_avg);
        const float32x4_t gap = vfmsq_f32(vabsq_f32(d_mid), v_half, vaddq_f32(v_wa, v_wb));

        const uint32x4_t ok = vandq_u32(
            vandq_u32(vcgeq_f32(align, v_cos), vcgeq_f32(ov, v_minov)),
            vandq_u32(vcgtq_f32(gap, v_gmin), vcleq_f32(gap, v_maxg)));
        vst1q_f32(out_ov + i, vbslq_f32(ok, ov, v_zero));
        vst1q_f32(out_gap + i, vbslq_f32(ok, gap, v_zero));
    }
    for (; i < n; ++i) {
        const float al = std::fabs(ux * vx[i] + uy * vy[i]);
        const float rx0 = bx[i] - ax, ry0 = by[i] - ay;
        const float rx1 = rx0 + vx[i] * len_b[i], ry1 = ry0 + vy[i] * len_b[i];
        const float tb0 = rx0 * ux + ry0 * uy, tb1 = rx1 * ux + ry1 * uy;
        const float lo = std::max(0.0f, std::min(tb0, tb1));
        const float hi = std::min(len_a, std::max(tb0, tb1));
        const float ov = hi - lo;
        const float d0 = rx0 * nx + ry0 * ny, d1 = rx1 * nx + ry1 * ny;
        const float tmid = 0.5f * (lo + hi);
        const float dt = tb1 - tb0;
        const float d_mid = (std::fabs(dt) > 1e-9f) ? (d0 + ((tmid - tb0) / dt) * (d1 - d0)) : (0.5f * (d0 + d1));
        const float gap = std::fabs(d_mid) - 0.5f * (wa + wb[i]);
        const bool ok = (al >= cos_thresh && ov >= min_overlap && gap > 0.005f && gap <= max_gap);
        out_ov[i] = ok ? ov : 0.0f;
        out_gap[i] = ok ? gap : 0.0f;
    }
#else
    for (size_t i = 0; i < n; ++i) {
        const float al = std::fabs(ux * vx[i] + uy * vy[i]);
        const float rx0 = bx[i] - ax, ry0 = by[i] - ay;
        const float rx1 = rx0 + vx[i] * len_b[i], ry1 = ry0 + vy[i] * len_b[i];
        const float tb0 = rx0 * ux + ry0 * uy, tb1 = rx1 * ux + ry1 * uy;
        const float lo = std::max(0.0f, std::min(tb0, tb1));
        const float hi = std::min(len_a, std::max(tb0, tb1));
        const float ov = hi - lo;
        const float d0 = rx0 * nx + ry0 * ny, d1 = rx1 * nx + ry1 * ny;
        const float tmid = 0.5f * (lo + hi);
        const float dt = tb1 - tb0;
        const float d_mid = (std::fabs(dt) > 1e-9f) ? (d0 + ((tmid - tb0) / dt) * (d1 - d0)) : (0.5f * (d0 + d1));
        const float gap = std::fabs(d_mid) - 0.5f * (wa + wb[i]);
        const bool ok = (al >= cos_thresh && ov >= min_overlap && gap > 0.005f && gap <= max_gap);
        out_ov[i] = ok ? ov : 0.0f;
        out_gap[i] = ok ? gap : 0.0f;
    }
#endif
}

}  // namespace xp

#endif  // XP_SIMD_HPP
