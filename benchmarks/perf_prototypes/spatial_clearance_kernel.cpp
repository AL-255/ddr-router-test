// C++17 ctypes DLL prototype: 2D Spatial Hash Grid for PCB clearance,
// width-restoration room calculation, crosstalk coupling scanner, and nudge vectors.
// Targets Stage 4.5 / 5A / 5B (elastic_optimizer.py & post_optimize.py).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float point_seg_dist2(float px, float py,
                                    float ax, float ay, float bx, float by,
                                    float* out_tx = nullptr, float* out_ty = nullptr) {
    const float dx = bx - ax;
    const float dy = by - ay;
    const float len2 = dx * dx + dy * dy;
    float t = 0.0f;
    if (len2 > 1e-12f) {
        t = clampf(((px - ax) * dx + (py - ay) * dy) / len2, 0.0f, 1.0f);
    }
    const float cx = ax + t * dx;
    const float cy = ay + t * dy;
    if (out_tx) *out_tx = cx;
    if (out_ty) *out_ty = cy;
    const float ex = px - cx;
    const float ey = py - cy;
    return ex * ex + ey * ey;
}

static inline float orient2d(float ax, float ay, float bx, float by, float cx, float cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

static inline bool segs_intersect(float ax, float ay, float bx, float by,
                                  float cx, float cy, float dx, float dy) {
    const float o1 = orient2d(ax, ay, bx, by, cx, cy);
    const float o2 = orient2d(ax, ay, bx, by, dx, dy);
    const float o3 = orient2d(cx, cy, dx, dy, ax, ay);
    const float o4 = orient2d(cx, cy, dx, dy, bx, by);
    if (((o1 > 0.0f && o2 < 0.0f) || (o1 < 0.0f && o2 > 0.0f)) &&
        ((o3 > 0.0f && o4 < 0.0f) || (o3 < 0.0f && o4 > 0.0f))) {
        return true;
    }
    return false;
}

static inline float seg_seg_dist2(float ax, float ay, float bx, float by,
                                  float cx, float cy, float dx, float dy) {
    if (segs_intersect(ax, ay, bx, by, cx, cy, dx, dy)) return 0.0f;
    float d0 = point_seg_dist2(ax, ay, cx, cy, dx, dy);
    float d1 = point_seg_dist2(bx, by, cx, cy, dx, dy);
    float d2 = point_seg_dist2(cx, cy, ax, ay, bx, by);
    float d3 = point_seg_dist2(dx, dy, ax, ay, bx, by);
    return std::min(std::min(d0, d1), std::min(d2, d3));
}

static inline bool layers_conflict(int32_t la, int32_t lb) {
    // -1 = through-all (via/PTH), 0..N = signal layers, -2 = non-Cu
    if (la == -2 || lb == -2) return false;
    if (la == -1 || lb == -1) return true;
    return la == lb;
}

struct SpatialGrid2D {
    float min_x = 0.0f, min_y = 0.0f, inv_cell = 1.0f;
    int32_t nx = 1, ny = 1;
    std::vector<int32_t> cell_head;
    std::vector<int32_t> next_node;
    std::vector<int32_t> node_obj;
    std::vector<uint32_t> seen_gen;
    uint32_t gen = 0;

    void build(int32_t count,
               const float* ax, const float* ay,
               const float* bx, const float* by,
               const float* radii,
               float cell_size) {
        if (count <= 0) {
            nx = ny = 1;
            cell_head.assign(1, -1);
            seen_gen.clear();
            return;
        }
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for (int32_t i = 0; i < count; ++i) {
            const float r = radii[i];
            x0 = std::min(x0, std::min(ax[i], bx[i]) - r);
            y0 = std::min(y0, std::min(ay[i], by[i]) - r);
            x1 = std::max(x1, std::max(ax[i], bx[i]) + r);
            y1 = std::max(y1, std::max(ay[i], by[i]) + r);
        }
        min_x = x0;
        min_y = y0;
        inv_cell = 1.0f / std::max(0.1f, cell_size);
        nx = std::max(1, std::min(1024, static_cast<int32_t>((x1 - x0) * inv_cell) + 1));
        ny = std::max(1, std::min(1024, static_cast<int32_t>((y1 - y0) * inv_cell) + 1));
        cell_head.assign(static_cast<size_t>(nx) * static_cast<size_t>(ny), -1);
        next_node.clear();
        node_obj.clear();
        next_node.reserve(static_cast<size_t>(count) * 4);
        node_obj.reserve(static_cast<size_t>(count) * 4);
        seen_gen.assign(static_cast<size_t>(count), 0u);
        gen = 0u;

        for (int32_t i = 0; i < count; ++i) {
            const float r = radii[i];
            int32_t cx0 = static_cast<int32_t>((std::min(ax[i], bx[i]) - r - min_x) * inv_cell);
            int32_t cx1 = static_cast<int32_t>((std::max(ax[i], bx[i]) + r - min_x) * inv_cell);
            int32_t cy0 = static_cast<int32_t>((std::min(ay[i], by[i]) - r - min_y) * inv_cell);
            int32_t cy1 = static_cast<int32_t>((std::max(ay[i], by[i]) + r - min_y) * inv_cell);
            cx0 = std::max(0, std::min(nx - 1, cx0));
            cx1 = std::max(0, std::min(nx - 1, cx1));
            cy0 = std::max(0, std::min(ny - 1, cy0));
            cy1 = std::max(0, std::min(ny - 1, cy1));
            for (int32_t cy = cy0; cy <= cy1; ++cy) {
                const int32_t row = cy * nx;
                for (int32_t cx = cx0; cx <= cx1; ++cx) {
                    const int32_t node_id = static_cast<int32_t>(node_obj.size());
                    node_obj.push_back(i);
                    next_node.push_back(cell_head[row + cx]);
                    cell_head[row + cx] = node_id;
                }
            }
        }
    }
};

extern "C" {

// Full Stage 5A width-restoration room + clearance + crosstalk scan in one pass.
// Inputs are flat SoA arrays of length `n_all` (obstacles + vias + pads + target segments).
// Segments with index in [seg_start, seg_start + n_segs) are evaluated for safe radius room.
// Returns total conflicting/coupled neighbor pairs inspected.
EXPORT int32_t spatial_width_restore_and_scan(
    int32_t n_all,
    int32_t seg_start,
    int32_t n_segs,
    const float* ax, const float* ay,
    const float* bx, const float* by,
    const float* radii,
    const float* drill_r,
    const int32_t* net_id,
    const int32_t* layer_id,
    const uint8_t* is_via,
    const uint8_t* is_locked,
    const float* target_radii,
    float search_dist,
    float trace_clr,
    float via_clr,
    float hole_clr,
    float width_step_mm,
    float r_floor,
    int32_t rounds,
    float* out_radii,
    float* out_nudge_x,
    float* out_nudge_y,
    float* out_crosstalk_score
) {
    SpatialGrid2D grid;
    grid.build(n_all, ax, ay, bx, by, radii, std::max(0.5f, search_dist));

    // Precompute neighbor pairs once (mirrors STRtree query -> iterative room pass)
    std::vector<int32_t> pair_i;
    std::vector<int32_t> pair_j;
    std::vector<float> pair_raw_dist;
    std::vector<float> pair_clr_pad;
    std::vector<float> pair_clr_hole;
    pair_i.reserve(static_cast<size_t>(n_segs) * 12);
    pair_j.reserve(static_cast<size_t>(n_segs) * 12);
    pair_raw_dist.reserve(static_cast<size_t>(n_segs) * 12);
    pair_clr_pad.reserve(static_cast<size_t>(n_segs) * 12);
    pair_clr_hole.reserve(static_cast<size_t>(n_segs) * 12);

    std::vector<float> cur_r(radii, radii + n_all);
    for (int32_t k = 0; k < n_segs; ++k) {
        const int32_t i = seg_start + k;
        cur_r[i] = is_locked[k] ? radii[i] : target_radii[k];
        out_nudge_x[k] = 0.0f;
        out_nudge_y[k] = 0.0f;
        out_crosstalk_score[k] = 0.0f;
    }

    const float sd2 = search_dist * search_dist;
    for (int32_t k = 0; k < n_segs; ++k) {
        const int32_t i = seg_start + k;
        const float iax = ax[i], iay = ay[i], ibx = bx[i], iby = by[i];
        const float pad = search_dist + radii[i];
        int32_t cx0 = static_cast<int32_t>((std::min(iax, ibx) - pad - grid.min_x) * grid.inv_cell);
        int32_t cx1 = static_cast<int32_t>((std::max(iax, ibx) + pad - grid.min_x) * grid.inv_cell);
        int32_t cy0 = static_cast<int32_t>((std::min(iay, iby) - pad - grid.min_y) * grid.inv_cell);
        int32_t cy1 = static_cast<int32_t>((std::max(iay, iby) + pad - grid.min_y) * grid.inv_cell);
        cx0 = std::max(0, std::min(grid.nx - 1, cx0));
        cx1 = std::max(0, std::min(grid.nx - 1, cx1));
        cy0 = std::max(0, std::min(grid.ny - 1, cy0));
        cy1 = std::max(0, std::min(grid.ny - 1, cy1));

        const int32_t in = net_id[i];
        const int32_t il = layer_id[i];
        const uint8_t iv = is_via[i];
        const float imx = 0.5f * (iax + ibx);
        const float imy = 0.5f * (iay + iby);
        const float idx_v = ibx - iax;
        const float idy_v = iby - iay;
        const float ilen = std::sqrt(idx_v * idx_v + idy_v * idy_v);
        const float itx = (ilen > 1e-6f) ? (idx_v / ilen) : 1.0f;
        const float ity = (ilen > 1e-6f) ? (idy_v / ilen) : 0.0f;

        const uint32_t my_gen = ++grid.gen;
        for (int32_t cy = cy0; cy <= cy1; ++cy) {
            const int32_t row = cy * grid.nx;
            for (int32_t cx = cx0; cx <= cx1; ++cx) {
                for (int32_t nd = grid.cell_head[row + cx]; nd >= 0; nd = grid.next_node[nd]) {
                    const int32_t j = grid.node_obj[nd];
                    if (grid.seen_gen[j] == my_gen) continue;
                    grid.seen_gen[j] = my_gen;
                    if (!layers_conflict(il, layer_id[j])) continue;
                    if (in == net_id[j] && !(iv && is_via[j] && i != j)) continue;

                    const float d2 = seg_seg_dist2(iax, iay, ibx, iby, ax[j], ay[j], bx[j], by[j]);
                    if (d2 > sd2) continue;
                    const float d = std::sqrt(d2);
                    const bool has_via = (iv != 0) || (is_via[j] != 0);
                    const float req_gap = has_via ? std::max(via_clr, trace_clr + 0.008f) : trace_clr;
                    const float ch = is_via[j]
                        ? (d - std::max(radii[j] + trace_clr + 0.008f, drill_r[j] + hole_clr + 0.008f))
                        : 10.0f;

                    pair_i.push_back(k);
                    pair_j.push_back(j);
                    pair_raw_dist.push_back(d);
                    pair_clr_pad.push_back(d - req_gap);
                    pair_clr_hole.push_back(ch);

                    // Crosstalk coupling metric & normal repulsion vector for parallel foreign segments
                    if (d < 0.60f && d > 1e-4f && !is_via[j] && ilen > 0.05f) {
                        const float jdx = bx[j] - ax[j];
                        const float jdy = by[j] - ay[j];
                        const float jlen = std::sqrt(jdx * jdx + jdy * jdy);
                        if (jlen > 0.05f) {
                            const float dot = std::fabs((itx * jdx + ity * jdy) / jlen);
                            if (dot > 0.85f) {
                                const float overlap = std::min(ilen, jlen);
                                const float w = dot * overlap / (d * d + 0.01f);
                                out_crosstalk_score[k] += w;
                                const float jmx = 0.5f * (ax[j] + bx[j]);
                                const float jmy = 0.5f * (ay[j] + by[j]);
                                const float rx = imx - jmx;
                                const float ry = imy - jmy;
                                // Project repulsion onto segment normal (-ity, itx)
                                const float nx_v = -ity, ny_v = itx;
                                const float sign = (rx * nx_v + ry * ny_v) >= 0.0f ? 1.0f : -1.0f;
                                const float push = std::max(0.0f, 0.45f - d) * sign * dot;
                                out_nudge_x[k] += nx_v * push;
                                out_nudge_y[k] += ny_v * push;
                            }
                        }
                    }
                }
            }
        }
    }

    // Iterative width restoration room solve (identical math to post_optimize.py)
    const float r_step = std::max(0.0005f, 0.5f * width_step_mm);
    const int32_t npairs = static_cast<int32_t>(pair_i.size());
    std::vector<float> room(static_cast<size_t>(n_segs), 10.0f);
    for (int32_t rd = 0; rd < std::max(1, rounds); ++rd) {
        std::fill(room.begin(), room.end(), 10.0f);
        for (int32_t p = 0; p < npairs; ++p) {
            const int32_t k = pair_i[p];
            const int32_t j = pair_j[p];
            const float pr = std::min(pair_clr_pad[p] - cur_r[j], pair_clr_hole[p]);
            if (pr < room[k]) room[k] = pr;
        }
        for (int32_t k = 0; k < n_segs; ++k) {
            const int32_t i = seg_start + k;
            if (is_locked[k]) {
                cur_r[i] = radii[i];
            } else {
                const float rc = room[k];
                const float tr = target_radii[k];
                if (rc >= tr - 1e-6f) {
                    cur_r[i] = tr;
                } else {
                    const float sr = std::floor((rc + 1e-7f) / r_step) * r_step;
                    cur_r[i] = clampf(sr, r_floor, tr);
                }
            }
        }
    }
    for (int32_t k = 0; k < n_segs; ++k) {
        out_radii[k] = cur_r[seg_start + k];
    }
    return npairs;
}

// Fast clearance-violation check for elastic optimizer step verification.
// Returns number of clearance violations found across [seg_start, seg_start + n_segs).
EXPORT int32_t spatial_check_clearances(
    int32_t n_all,
    int32_t seg_start,
    int32_t n_segs,
    const float* ax, const float* ay,
    const float* bx, const float* by,
    const float* radii,
    const int32_t* net_id,
    const int32_t* layer_id,
    const uint8_t* is_via,
    float min_clr,
    float* out_min_gap
) {
    SpatialGrid2D grid;
    grid.build(n_all, ax, ay, bx, by, radii, 0.8f);
    int32_t violations = 0;
    float worst = 1e9f;
    for (int32_t k = 0; k < n_segs; ++k) {
        const int32_t i = seg_start + k;
        const float iax = ax[i], iay = ay[i], ibx = bx[i], iby = by[i];
        const float pad = min_clr + radii[i] + 0.35f;
        int32_t cx0 = std::max(0, std::min(grid.nx - 1, static_cast<int32_t>((std::min(iax, ibx) - pad - grid.min_x) * grid.inv_cell)));
        int32_t cx1 = std::max(0, std::min(grid.nx - 1, static_cast<int32_t>((std::max(iax, ibx) + pad - grid.min_x) * grid.inv_cell)));
        int32_t cy0 = std::max(0, std::min(grid.ny - 1, static_cast<int32_t>((std::min(iay, iby) - pad - grid.min_y) * grid.inv_cell)));
        int32_t cy1 = std::max(0, std::min(grid.ny - 1, static_cast<int32_t>((std::max(iay, iby) + pad - grid.min_y) * grid.inv_cell)));
        const int32_t in = net_id[i];
        const int32_t il = layer_id[i];
        const float ir = radii[i];
        const uint32_t my_gen = ++grid.gen;
        for (int32_t cy = cy0; cy <= cy1; ++cy) {
            const int32_t row = cy * grid.nx;
            for (int32_t cx = cx0; cx <= cx1; ++cx) {
                for (int32_t nd = grid.cell_head[row + cx]; nd >= 0; nd = grid.next_node[nd]) {
                    const int32_t j = grid.node_obj[nd];
                    if (grid.seen_gen[j] == my_gen) continue;
                    grid.seen_gen[j] = my_gen;
                    if (!layers_conflict(il, layer_id[j])) continue;
                    if (in == net_id[j] && !(is_via[i] && is_via[j] && i != j)) continue;
                    const float d = std::sqrt(seg_seg_dist2(iax, iay, ibx, iby, ax[j], ay[j], bx[j], by[j]));
                    const float gap = d - ir - radii[j];
                    if (gap < worst) worst = gap;
                    if (gap < min_clr) ++violations;
                }
            }
        }
    }
    if (out_min_gap) *out_min_gap = worst;
    return violations;
}

}  // extern "C"
