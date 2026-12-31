#pragma once

// Bitmask Dial queue and 8-neighbor kernels from benchmarks/perf_prototypes/xp_simd.hpp.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if !defined(XP_FORCE_SCALAR) && (defined(_M_ARM64) || defined(__aarch64__))
#  define XP_SIMD_NEON 1
#  define XP_SIMD_AVX2 0
#  include <arm_neon.h>
#  if defined(_MSC_VER)
#    include <intrin.h>
#  endif
#elif !defined(XP_FORCE_SCALAR) && defined(__AVX2__)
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

    XP_FORCEINLINE void push(int key, const T &val) {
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

}  // namespace xp
