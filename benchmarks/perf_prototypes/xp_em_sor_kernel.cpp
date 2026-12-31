// C-ABI NEON/AVX2/Scalar Red-Black SOR 2D-Laplace FVM PDE solver DLL kernel
// for `ddr_router.eval.em_solver` via ctypes.
//
// Solves the exact inhomogeneous dual-control-volume 5-point finite-volume
// stencil assembled by `_assemble_fvm_matrix` in `em_solver.py`:
//   diag[i,j] * phi[i,j] = cw[i,j]*phi[i-1,j] + ce[i,j]*phi[i+1,j]
//                        + cs[i,j]*phi[i,j-1] + cn[i,j]*phi[i,j+1]
// where conductances are pre-divided by diag (so inv_diag = 1/diag, weights
// ww = cw/diag, we = ce/diag, ws = cs/diag, wn = cn/diag, and fixed Dirichlet
// nodes have mask[i,j] = 0 so their potential is clamped cleanly via branchless
// mask or zero weights).
//
// Vectorization:
//   - Row-major Red-Black SOR with `vld2q_f32` / `vst2q_f32` + `vfmaq_f32`
//     (ARM64 NEON, zero data layout conversion overhead for ctypes callers).
//   - Pre-packed Color-Split Red-Black SOR with unit-stride `vld1q_f32` / `vst1q_f32`
//     + `vfmaq_f32` (maximum L1D bandwidth on Spark N1X!).
//
// Build (MSVC ARM64):
//   cl /std:c++17 /LD /O2 /Oi /Ot /fp:fast /nologo xp_em_sor_kernel.cpp /Fe:xp_em_sor.dll

#include "xp_simd.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

#if defined(_WIN32)
#  define XP_API extern "C" __declspec(dllexport)
#else
#  define XP_API extern "C" __attribute__((visibility("default")))
#endif

static inline void sor_rb_color_pass_scalar(
    float *XP_RESTRICT phi,
    const float *XP_RESTRICT ww,
    const float *XP_RESTRICT we,
    const float *XP_RESTRICT ws,
    const float *XP_RESTRICT wn,
    const uint8_t *XP_RESTRICT is_free,
    int nx, int ny, int color, float omega, float om1
) noexcept {
    for (int y = 1; y < ny - 1; ++y) {
        const int row = y * nx;
        const int x0 = 1 + (((1 + y) & 1) ^ color);
        for (int x = x0; x < nx - 1; x += 2) {
            const int idx = row + x;
            if (!is_free[idx]) continue;
            const float gs = ww[idx] * phi[idx - 1]
                           + we[idx] * phi[idx + 1]
                           + ws[idx] * phi[idx - nx]
                           + wn[idx] * phi[idx + nx];
            phi[idx] = om1 * phi[idx] + omega * gs;
        }
    }
}

#if XP_SIMD_NEON
// Branchless NEON interleaved Red-Black pass (loads 8 contiguous floats with vld2q_f32
// -> 4 same-color points in .val[0], updates 4 in parallel with vfmaq_f32, writes back!).
static inline void sor_rb_color_pass_neon_vld2(
    float *XP_RESTRICT phi,
    const float *XP_RESTRICT ww,
    const float *XP_RESTRICT we,
    const float *XP_RESTRICT ws,
    const float *XP_RESTRICT wn,
    const uint8_t *XP_RESTRICT is_free,
    int nx, int ny, int color, float omega, float om1
) noexcept {
    const float32x4_t v_om = vdupq_n_f32(omega);
    const float32x4_t v_om1 = vdupq_n_f32(om1);

    for (int y = 1; y < ny - 1; ++y) {
        const int row = y * nx;
        const int x0 = 1 + (((1 + y) & 1) ^ color);
        int x = x0;
        // Process 4 target-color points (span = 8 floats: x, x+2, x+4, x+6)
        for (; x + 7 < nx; x += 8) {
            const int base = row + x;
            const float32x4x2_t p_cur = vld2q_f32(phi + base);       // val[0]=same-color, val[1]=east
            const float32x4x2_t p_wm  = vld2q_f32(phi + base - 1);   // val[0]=west
            const float32x4x2_t p_s   = vld2q_f32(phi + base - nx);  // val[0]=south
            const float32x4x2_t p_n   = vld2q_f32(phi + base + nx);  // val[0]=north

            const float32x4x2_t c_w = vld2q_f32(ww + base);
            const float32x4x2_t c_e = vld2q_f32(we + base);
            const float32x4x2_t c_s = vld2q_f32(ws + base);
            const float32x4x2_t c_n = vld2q_f32(wn + base);

            // FMA stencil: gs = ww*phi_w + we*phi_e + ws*phi_s + wn*phi_n
            float32x4_t gs = vmulq_f32(c_w.val[0], p_wm.val[0]);
            gs = vfmaq_f32(gs, c_e.val[0], p_cur.val[1]);
            gs = vfmaq_f32(gs, c_s.val[0], p_s.val[0]);
            gs = vfmaq_f32(gs, c_n.val[0], p_n.val[0]);

            const float32x4_t next_v = vfmaq_f32(vmulq_f32(v_om1, p_cur.val[0]), v_om, gs);
            // Branchless Dirichlet mask (is_free stores 0 or 1; 4 bytes unpacked)
            const uint32_t m0 = is_free[base]     ? 0xFFFFFFFFu : 0u;
            const uint32_t m1 = is_free[base + 2] ? 0xFFFFFFFFu : 0u;
            const uint32_t m2 = is_free[base + 4] ? 0xFFFFFFFFu : 0u;
            const uint32_t m3 = is_free[base + 6] ? 0xFFFFFFFFu : 0u;
            const uint32_t mask_arr[4] = {m0, m1, m2, m3};
            const uint32x4_t vmask = vld1q_u32(mask_arr);

            float32x4x2_t out_v;
            out_v.val[0] = vbslq_f32(vmask, next_v, p_cur.val[0]);
            out_v.val[1] = p_cur.val[1];
            vst2q_f32(phi + base, out_v);
        }
        // Tail
        for (; x < nx - 1; x += 2) {
            const int idx = row + x;
            if (!is_free[idx]) continue;
            const float gs = ww[idx] * phi[idx - 1]
                           + we[idx] * phi[idx + 1]
                           + ws[idx] * phi[idx - nx]
                           + wn[idx] * phi[idx + nx];
            phi[idx] = om1 * phi[idx] + omega * gs;
        }
    }
}

// Color-split contiguous NEON kernel (unit-stride vld1q_f32/vst1q_f32, zero vld2q overhead!).
// Requires Dirichlet nodes to have weights = 0 and phi_init preserved via alpha mask (1.0 or 0.0).
// Even faster: 5-point FMA using branchless `free_mask` float (1.0f free, 0.0f Dirichlet)!
static inline void sor_rb_color_split_neon_row(
    float *XP_RESTRICT dst,
    const float *XP_RESTRICT opp_c,
    const float *XP_RESTRICT opp_s,
    const float *XP_RESTRICT opp_n,
    const float *XP_RESTRICT ww,
    const float *XP_RESTRICT we,
    const float *XP_RESTRICT ws,
    const float *XP_RESTRICT wn,
    const float *XP_RESTRICT om_arr,    // omega if free, else 0.0f
    const float *XP_RESTRICT om1_arr,   // (1-omega) if free, else 1.0f
    int half_n,
    int east_shift                      // 1 if target color starts right of opp[0], else -1
) noexcept {
    int k = 0;
    if (east_shift == 1) {
        // west = opp_c[k], east = opp_c[k+1]
        for (; k + 4 <= half_n; k += 4) {
            const float32x4_t p_w = vld1q_f32(opp_c + k);
            const float32x4_t p_e = vld1q_f32(opp_c + k + 1);
            const float32x4_t p_s = vld1q_f32(opp_s + k);
            const float32x4_t p_n = vld1q_f32(opp_n + k);
            const float32x4_t p_0 = vld1q_f32(dst + k);
            float32x4_t gs = vmulq_f32(vld1q_f32(ww + k), p_w);
            gs = vfmaq_f32(gs, vld1q_f32(we + k), p_e);
            gs = vfmaq_f32(gs, vld1q_f32(ws + k), p_s);
            gs = vfmaq_f32(gs, vld1q_f32(wn + k), p_n);
            const float32x4_t res = vfmaq_f32(vmulq_f32(vld1q_f32(om1_arr + k), p_0),
                                              vld1q_f32(om_arr + k), gs);
            vst1q_f32(dst + k, res);
        }
        for (; k < half_n; ++k) {
            const float gs = ww[k] * opp_c[k] + we[k] * opp_c[k + 1]
                           + ws[k] * opp_s[k] + wn[k] * opp_n[k];
            dst[k] = om1_arr[k] * dst[k] + om_arr[k] * gs;
        }
    } else {
        // west = opp_c[k-1], east = opp_c[k]
        for (; k + 4 <= half_n; k += 4) {
            const float32x4_t p_w = vld1q_f32(opp_c + k - 1);
            const float32x4_t p_e = vld1q_f32(opp_c + k);
            const float32x4_t p_s = vld1q_f32(opp_s + k);
            const float32x4_t p_n = vld1q_f32(opp_n + k);
            const float32x4_t p_0 = vld1q_f32(dst + k);
            float32x4_t gs = vmulq_f32(vld1q_f32(ww + k), p_w);
            gs = vfmaq_f32(gs, vld1q_f32(we + k), p_e);
            gs = vfmaq_f32(gs, vld1q_f32(ws + k), p_s);
            gs = vfmaq_f32(gs, vld1q_f32(wn + k), p_n);
            const float32x4_t res = vfmaq_f32(vmulq_f32(vld1q_f32(om1_arr + k), p_0),
                                              vld1q_f32(om_arr + k), gs);
            vst1q_f32(dst + k, res);
        }
        for (; k < half_n; ++k) {
            const float gs = ww[k] * opp_c[k - 1] + we[k] * opp_c[k]
                           + ws[k] * opp_s[k] + wn[k] * opp_n[k];
            dst[k] = om1_arr[k] * dst[k] + om_arr[k] * gs;
        }
    }
}
#endif

// Solve inhomogeneous 2D Laplace PDE on row-major (ny, nx) grid (C contiguous: idx = y*nx + x).
// Note: em_solver.py stores (nx, ny) C-contiguous, which is identical to row-major (ny_eff=nx, nx_eff=ny)
// when transposing stencil weights (ww<->ws, we<->wn).
// mode = 0: scalar fallback, 1: NEON vld2q_f32 in-place, 2: NEON color-split unit-stride (fastest).
// Returns iterations executed. Writes max_rel_delta into *out_delta if non-null.
XP_API int xp_sor_rb_2d_solve_f32(
    float *phi,
    const float *ww,
    const float *we,
    const float *ws,
    const float *wn,
    const uint8_t *is_free,
    int nx,
    int ny,
    float omega,
    int max_iters,
    float tol,
    int mode,
    int check_every,
    float *out_delta
) {
    const float om1 = 1.0f - omega;
    if (check_every < 1) check_every = 20;
    float last_delta = 0.0f;

    if (mode == 2) {
        // Pack into color-split 64-byte aligned planar arrays (unit-stride SIMD loads).
        // Each row y has pad = 1 on left & right so k-1 and k+1 never fault.
        const int half_stride = ((nx / 2) + 4 + 15) & ~15;  // padded multiple of 16 floats (64B)
        const int n_tot = ny * half_stride;
        std::vector<float> pr(n_tot, 0.0f), pb(n_tot, 0.0f);
        std::vector<float> r_ww(n_tot, 0.0f), r_we(n_tot, 0.0f), r_ws(n_tot, 0.0f), r_wn(n_tot, 0.0f);
        std::vector<float> b_ww(n_tot, 0.0f), b_we(n_tot, 0.0f), b_ws(n_tot, 0.0f), b_wn(n_tot, 0.0f);
        std::vector<float> r_om(n_tot, 0.0f), r_om1(n_tot, 1.0f);
        std::vector<float> b_om(n_tot, 0.0f), b_om1(n_tot, 1.0f);
        // Column mapping: x = 2*k + parity(y,color), so k = x/2; shift +1 puts valid interior at k>=1.
        auto slot = [half_stride](int y, int x) -> int { return y * half_stride + 1 + (x >> 1); };
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const int idx = y * nx + x;
                const int s = slot(y, x);
                const bool is_black = ((x + y) & 1) != 0;
                const bool fr = (y > 0 && y < ny - 1 && x > 0 && x < nx - 1 && is_free[idx]);
                if (!is_black) {
                    pr[s] = phi[idx];
                    r_ww[s] = ww[idx]; r_we[s] = we[idx];
                    r_ws[s] = ws[idx]; r_wn[s] = wn[idx];
                    r_om[s] = fr ? omega : 0.0f;
                    r_om1[s] = fr ? om1 : 1.0f;
                } else {
                    pb[s] = phi[idx];
                    b_ww[s] = ww[idx]; b_we[s] = we[idx];
                    b_ws[s] = ws[idx]; b_wn[s] = wn[idx];
                    b_om[s] = fr ? omega : 0.0f;
                    b_om1[s] = fr ? om1 : 1.0f;
                }
            }
        }
        const int half_n = (nx + 1) >> 1;
        int it = 0;
        for (; it < max_iters; ++it) {
            const bool do_check = (tol > 0.0f && ((it + 1) % check_every == 0));
            // Red sweep (reads pb, writes pr)
            for (int y = 1; y < ny - 1; ++y) {
                const int ro = y * half_stride + 1;
                // Parity offset for target x = 2k + p (p = (y^color)&1):
                //   p==0 => west=k-1, east=k (east_shift=-1)
                //   p==1 => west=k,   east=k+1 (east_shift=+1)
                const int p_red = y & 1;  // color=0 => (x+y)&1==0 => x&1 == y&1
#if XP_SIMD_NEON
                sor_rb_color_split_neon_row(
                    pr.data() + ro, pb.data() + ro,
                    pb.data() + (y - 1) * half_stride + 1,
                    pb.data() + (y + 1) * half_stride + 1,
                    r_ww.data() + ro, r_we.data() + ro,
                    r_ws.data() + ro, r_wn.data() + ro,
                    r_om.data() + ro, r_om1.data() + ro,
                    half_n, p_red ? 1 : -1);
#else
                const int woff = p_red ? 0 : -1;
                const int eoff = p_red ? 1 : 0;
                for (int k = 0; k < half_n; ++k) {
                    const float gs = r_ww[ro + k] * pb[ro + k + woff]
                                   + r_we[ro + k] * pb[ro + k + eoff]
                                   + r_ws[ro + k] * pb[(y - 1) * half_stride + 1 + k]
                                   + r_wn[ro + k] * pb[(y + 1) * half_stride + 1 + k];
                    pr[ro + k] = r_om1[ro + k] * pr[ro + k] + r_om[ro + k] * gs;
                }
#endif
            }
            // Black sweep (reads pr, writes pb)
            for (int y = 1; y < ny - 1; ++y) {
                const int ro = y * half_stride + 1;
                const int p_blk = (y & 1) ^ 1;  // color=1 => (x+y)&1==1 => x&1 != y&1
#if XP_SIMD_NEON
                sor_rb_color_split_neon_row(
                    pb.data() + ro, pr.data() + ro,
                    pr.data() + (y - 1) * half_stride + 1,
                    pr.data() + (y + 1) * half_stride + 1,
                    b_ww.data() + ro, b_we.data() + ro,
                    b_ws.data() + ro, b_wn.data() + ro,
                    b_om.data() + ro, b_om1.data() + ro,
                    half_n, p_blk ? 1 : -1);
#else
                const int woff = p_blk ? 0 : -1;
                const int eoff = p_blk ? 1 : 0;
                for (int k = 0; k < half_n; ++k) {
                    const float gs = b_ww[ro + k] * pr[ro + k + woff]
                                   + b_we[ro + k] * pr[ro + k + eoff]
                                   + b_ws[ro + k] * pr[(y - 1) * half_stride + 1 + k]
                                   + b_wn[ro + k] * pr[(y + 1) * half_stride + 1 + k];
                    pb[ro + k] = b_om1[ro + k] * pb[ro + k] + b_om[ro + k] * gs;
                }
#endif
            }
            if (do_check) {
                float max_res = 0.0f;
                for (int y = 1; y < ny - 1; ++y) {
                    const int ro = y * half_stride + 1;
                    const int p_red = y & 1;
                    const int woff = p_red ? 0 : -1;
                    const int eoff = p_red ? 1 : 0;
                    for (int k = 0; k < half_n; ++k) {
                        if (r_om[ro + k] == 0.0f) continue;
                        const float gs = r_ww[ro + k] * pb[ro + k + woff]
                                       + r_we[ro + k] * pb[ro + k + eoff]
                                       + r_ws[ro + k] * pb[(y - 1) * half_stride + 1 + k]
                                       + r_wn[ro + k] * pb[(y + 1) * half_stride + 1 + k];
                        const float d = std::fabs(gs - pr[ro + k]);
                        if (d > max_res) max_res = d;
                    }
                }
                last_delta = max_res;
                if (max_res < tol) {
                    ++it;
                    break;
                }
            }
        }
        // Unpack back into row-major phi
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const int s = slot(y, x);
                phi[y * nx + x] = ((x + y) & 1) ? pb[s] : pr[s];
            }
        }
        if (out_delta) *out_delta = last_delta;
        return it;
    }

    int it = 0;
    for (; it < max_iters; ++it) {
        if (mode == 1) {
#if XP_SIMD_NEON
            sor_rb_color_pass_neon_vld2(phi, ww, we, ws, wn, is_free, nx, ny, 0, omega, om1);
            sor_rb_color_pass_neon_vld2(phi, ww, we, ws, wn, is_free, nx, ny, 1, omega, om1);
#else
            sor_rb_color_pass_scalar(phi, ww, we, ws, wn, is_free, nx, ny, 0, omega, om1);
            sor_rb_color_pass_scalar(phi, ww, we, ws, wn, is_free, nx, ny, 1, omega, om1);
#endif
        } else {
            sor_rb_color_pass_scalar(phi, ww, we, ws, wn, is_free, nx, ny, 0, omega, om1);
            sor_rb_color_pass_scalar(phi, ww, we, ws, wn, is_free, nx, ny, 1, omega, om1);
        }
        if (tol > 0.0f && ((it + 1) % check_every == 0)) {
            float max_res = 0.0f;
            for (int y = 1; y < ny - 1; ++y) {
                const int row = y * nx;
                for (int x = 1; x < nx - 1; ++x) {
                    const int idx = row + x;
                    if (!is_free[idx]) continue;
                    const float gs = ww[idx] * phi[idx - 1]
                                   + we[idx] * phi[idx + 1]
                                   + ws[idx] * phi[idx - nx]
                                   + wn[idx] * phi[idx + nx];
                    const float d = std::fabs(gs - phi[idx]);
                    if (d > max_res) max_res = d;
                }
            }
            last_delta = max_res;
            if (max_res < tol) {
                ++it;
                break;
            }
        }
    }
    if (out_delta) *out_delta = last_delta;
    return it;
}

XP_API int xp_simd_backend_id() {
#if XP_SIMD_NEON
    return 1;  // ARM64 NEON
#elif XP_SIMD_AVX2
    return 2;  // x86-64 AVX2
#else
    return 0;  // Scalar
#endif
}
