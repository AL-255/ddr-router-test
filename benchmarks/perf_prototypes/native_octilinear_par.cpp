// Pillar 2 C++17 Parallelism Prototype & Benchmark for native_octilinear.cpp
// Benchmarks strictly in %TEMP%\ddr_perf_bench_par\ on real exported Zynq-7020 & Kintex-7 specs:
//   1. Parallel Y-stripe static obstacle + void_poly/void_rect/void_seg LUT rasterization
//   2. Actual-Path-Tile Conflict-Graph Coloring Wavefront Pathfinder (--threads T)
//   3. Portfolio Multi-Seed Speculative Racing (--portfolio s1,s2,...) sharing immutable BaseCell grid
//   4. Exact Spark N1X L2 (25.6 MB) / L3 (24.5 MB) cache footprint per worker
//
// Zero legacy vendor tokens. Strict XP naming.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;

static inline double ms_since(Clock::time_point t0) {
    return chrono::duration<double, milli>(Clock::now() - t0).count();
}

static constexpr int INF_COST = 100000000;
static constexpr int MAXC = 80000;

struct RectBox {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int layer_pref = -1;
    int penalty = 0;
    inline bool contains(int x, int y) const {
        return x >= x0 && x <= x1 && y >= y0 && y <= y1;
    }
};

struct HubPt { int x = 0, y = 0, z = 0; };
using Path = vector<int>;

struct NetDef {
    int id = 0;
    string name;
    int is_pair = 0;
    int is_data = 0;
    Path pins;
    vector<RectBox> corridors;
    vector<HubPt> hubs;
    bool has_corridor = false;
    inline bool pair() const { return is_pair != 0; }
    inline bool data() const { return is_data != 0; }
};

struct DiskOffset { int dx = 0, dy = 0, r2 = 0; };

struct PendingFixed {
    int layer = 0, owner = -1;
    double ax = 0, ay = 0, bx = 0, by = 0, r = 0;
};
struct PendingVoidRect { int layer = 1, x0 = 0, y0 = 0, x1 = 0, y1 = 0, penalty = 40; };
struct PendingVoidSeg { int layer = 1; double ax = 0, ay = 0, bx = 0, by = 0, r = 0.45; int penalty = 40; };
struct PendingVoidPoly { int layer = 1, penalty = 40; vector<pair<double, double>> pts; };

// Original Cell layout (for exact sizeof comparison)
struct OrigCell {
    int owner = 0;
    int hist = 0;
    int busy = 0;
    int soft = 0;
    int void_pen = 0;
    bool neck = false;
};

// Original Node layout (24 B) vs Compact Node (16 B)
struct OrigNode {
    int seen = 0, dist = 0, prev = -1, dir = 8, done = 0, last_via = -1;
};

// Split Immutable BaseCell (8 B, shared read-only across all threads!)
struct BaseCell {
    int32_t owner = 0;
    uint16_t void_pen = 0;
    uint8_t neck = 0;
    uint8_t pad = 0;
    inline void block(int n) { owner = (!owner || owner == n) ? n : -1; }
};

// Compact Dynamic Cell (8 B, mutable per-instance / wave-committed)
struct DynCell {
    uint16_t hist = 0;
    int16_t busy = 0;
    int16_t soft = 0;
    uint16_t pad = 0;
};

// Compact Thread-Local A* Node (16 B -> 33% smaller than OrigNode 24 B!)
struct CompactNode {
    uint32_t seen = 0;      // generation counter (replaces separate done!)
    int32_t dist = 0;
    int32_t prev = -1;
    uint8_t dir = 8;
    uint8_t closed = 0;     // 0/1
    int16_t pad = 0;
};

struct Item { int i = 0, g = 0; };

struct BaseGrid {
    int W = 720, H = 640, N = 720 * 640, NLAYERS = 2, LN = 2 * 720 * 640, MARGIN = 12;
    int exact_data_vias = 0, open_r2 = 6, max_data_vias = 2, max_acc_vias = 4;
    int ortho_bias = 0, inner_bonus = 0, global_out_penalty = 8;
    RectBox global_soft_box;
    bool has_global_soft_box = false;
    vector<RectBox> neck_boxes;
    vector<DiskOffset> disk;
    vector<BaseCell> base;
    vector<NetDef> nets;
    unordered_map<string, int> net_name_to_idx;

    vector<PendingFixed> pending_fixed;
    vector<PendingVoidRect> pending_void_rects;
    vector<PendingVoidSeg> pending_void_segs;
    vector<PendingVoidPoly> pending_void_polys;

    inline int X(int i) const { return i % W; }
    inline int Y(int i) const { return (i % N) / W; }
    inline int layer_of(int i) const { return i / N; }
    inline int idx(int x, int y, int z) const { return x + W * y + N * z; }
    inline int via_idx(int i) const { return LN + (i % N); }
    inline bool is_jump(int a, int b) const { return a / N != b / N; }
    inline int octile(int i, int j) const {
        int dx = abs(X(i) - X(j));
        int dy = abs(Y(i) - Y(j));
        return 10 * max(dx, dy) + 4 * min(dx, dy);
    }
    inline int dist2_2d(int a, int b) const {
        int dx = X(a) - X(b), dy = Y(a) - Y(b);
        return dx * dx + dy * dy;
    }
};

static inline bool point_in_poly(double px, double py, const vector<pair<double, double>> &pts) {
    bool inside = false;
    size_t n = pts.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        double xi = pts[i].first, yi = pts[i].second;
        double xj = pts[j].first, yj = pts[j].second;
        if (((yi > py) != (yj > py)) &&
            (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-18) + xi)) {
            inside = !inside;
        }
    }
    return inside;
}

static double parse_board_file(BaseGrid &g, const string &board_file) {
    auto t0 = Clock::now();
    ifstream f(board_file);
    if (!f) throw runtime_error("Cannot open board file: " + board_file);
    bool initialized = false;
    vector<pair<string, RectBox>> pending_corridors;
    vector<pair<string, HubPt>> pending_hubs;

    string tag;
    while (f >> tag) {
        if (tag == "board") {
            string hdr_line;
            getline(f, hdr_line);
            istringstream hdr(hdr_line);
            int w = 0, h = 0, m = 0, nl = 2;
            if (!(hdr >> w >> h >> m)) throw runtime_error("Malformed board header");
            if (!(hdr >> nl)) nl = 2;
            g.W = w; g.H = h; g.N = w * h; g.NLAYERS = nl; g.LN = nl * g.N; g.MARGIN = m;
            initialized = true;
        } else if (tag == "neck") {
            RectBox nb; f >> nb.x0 >> nb.y0 >> nb.x1 >> nb.y1;
            g.neck_boxes.push_back(nb);
        } else if (tag == "softbox") {
            f >> g.global_soft_box.x0 >> g.global_soft_box.y0
              >> g.global_soft_box.x1 >> g.global_soft_box.y1 >> g.global_out_penalty;
            g.has_global_soft_box = true;
        } else if (tag == "corridor") {
            string nn; RectBox cb;
            f >> nn >> cb.x0 >> cb.y0 >> cb.x1 >> cb.y1 >> cb.layer_pref >> cb.penalty;
            pending_corridors.emplace_back(nn, cb);
        } else if (tag == "hub") {
            string nn; HubPt hp; f >> nn >> hp.x >> hp.y >> hp.z;
            pending_hubs.emplace_back(nn, hp);
        } else if (tag == "fixed") {
            PendingFixed pf;
            f >> pf.layer >> pf.owner >> pf.ax >> pf.ay >> pf.bx >> pf.by >> pf.r;
            g.pending_fixed.push_back(pf);
        } else if (tag == "void_rect") {
            PendingVoidRect vr;
            f >> vr.layer >> vr.x0 >> vr.y0 >> vr.x1 >> vr.y1 >> vr.penalty;
            g.pending_void_rects.push_back(vr);
        } else if (tag == "void_seg") {
            PendingVoidSeg vs;
            f >> vs.layer >> vs.ax >> vs.ay >> vs.bx >> vs.by >> vs.r >> vs.penalty;
            g.pending_void_segs.push_back(vs);
        } else if (tag == "void_poly") {
            PendingVoidPoly vp; int cnt = 0;
            f >> vp.layer >> vp.penalty >> cnt;
            for (int j = 0; j < cnt; ++j) {
                double px, py; f >> px >> py;
                vp.pts.emplace_back(px * 10.0, py * 10.0);
            }
            if (vp.pts.size() >= 3) g.pending_void_polys.push_back(move(vp));
        } else if (tag == "exact_data_vias") { f >> g.exact_data_vias; }
        else if (tag == "open_r2") { f >> g.open_r2; }
        else if (tag == "ortho_bias") { f >> g.ortho_bias; }
        else if (tag == "inner_bonus") { f >> g.inner_bonus; }
        else if (tag == "via_caps") { f >> g.max_data_vias >> g.max_acc_vias; }
        else if (tag == "net") {
            NetDef s; int cnt = 0;
            f >> s.id >> s.name >> s.is_pair >> s.is_data >> cnt;
            for (int j = 0; j < cnt; ++j) {
                int x, y, z; f >> x >> y >> z;
                x = clamp(x, g.MARGIN, g.W - g.MARGIN - 1);
                y = clamp(y, g.MARGIN, g.H - g.MARGIN - 1);
                z = clamp(z, 0, g.NLAYERS - 1);
                s.pins.push_back(g.idx(x, y, z));
            }
            g.net_name_to_idx[s.name] = int(g.nets.size());
            g.nets.push_back(move(s));
        } else {
            string rest; getline(f, rest);
        }
    }
    if (!initialized) throw runtime_error("Missing board header");
    for (const auto &[nn, cb] : pending_corridors) {
        auto it = g.net_name_to_idx.find(nn);
        if (it != g.net_name_to_idx.end()) {
            g.nets[it->second].corridors.push_back(cb);
            g.nets[it->second].has_corridor = true;
        }
    }
    for (const auto &[nn, hp] : pending_hubs) {
        auto it = g.net_name_to_idx.find(nn);
        if (it != g.net_name_to_idx.end()) g.nets[it->second].hubs.push_back(hp);
    }
    g.disk.clear();
    int max_r2 = max(25, g.open_r2 + 4);
    int max_r = int(ceil(sqrt(double(max_r2))));
    for (int dx = -max_r; dx <= max_r; ++dx)
        for (int dy = -max_r; dy <= max_r; ++dy) {
            int r2 = dx * dx + dy * dy;
            if (r2 <= max_r2) g.disk.push_back({dx, dy, r2});
        }
    return ms_since(t0);
}

// Disjoint Y-stripe parallel rasterization (zero locks, zero atomics, bit-exact!)
static double rasterize_base_grid(BaseGrid &g, int threads) {
    auto t0 = Clock::now();
    const size_t total = size_t(g.NLAYERS + 1) * size_t(g.N);
    g.base.assign(total, BaseCell{});

    // Precompute bounding boxes for void_poly so stripes skip non-overlapping polys in O(1)
    struct PolyBBox { int ix0, iy0, ix1, iy1; };
    vector<PolyBBox> pboxes(g.pending_void_polys.size());
    for (size_t i = 0; i < g.pending_void_polys.size(); ++i) {
        double minx = 1e9, miny = 1e9, maxx = -1e9, maxy = -1e9;
        for (const auto &[px, py] : g.pending_void_polys[i].pts) {
            minx = min(minx, px); maxx = max(maxx, px);
            miny = min(miny, py); maxy = max(maxy, py);
        }
        pboxes[i] = {max(0, int(floor(minx))), max(0, int(floor(miny))),
                     min(g.W - 1, int(ceil(maxx))), min(g.H - 1, int(ceil(maxy)))};
    }

    auto stripe_fn = [&](int ys, int ye) {
        const int W = g.W, H = g.H, N = g.N, NL = g.NLAYERS, M = g.MARGIN;
        // 1. Margin keepouts
        for (int y = ys; y < ye; ++y) {
            const bool y_out = (y < M || y >= H - M);
            for (int x = 0; x < W; ++x) {
                if (y_out || x < M || x >= W - M) {
                    int b = x + W * y;
                    for (int z = 0; z < NL; ++z) g.base[b + z * N].block(-1);
                }
            }
        }
        // 2. Neck boxes
        for (const auto &nb : g.neck_boxes) {
            int y0 = max(ys, nb.y0), y1 = min(ye - 1, nb.y1);
            int x0 = max(0, nb.x0), x1 = min(W - 1, nb.x1);
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    int b = x + W * y;
                    for (int z = 0; z < NL; ++z) g.base[b + z * N].neck = 1;
                    g.base[g.via_idx(b)].neck = 1;
                }
            }
        }
        // 3. void_rect
        for (const auto &vr : g.pending_void_rects) {
            int y0 = max(ys, vr.y0), y1 = min(ye - 1, vr.y1);
            if (y0 > y1) continue;
            const bool all_sig = (vr.layer == -1) || (NL == 2 && vr.layer == 2);
            int x0 = max(0, vr.x0), x1 = min(W - 1, vr.x1);
            uint16_t pen = uint16_t(clamp(vr.penalty, 0, 65535));
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    for (int z = 0; z < NL; ++z) {
                        if (all_sig || vr.layer == z) {
                            auto &c = g.base[x + W * y + z * N];
                            if (pen > c.void_pen) c.void_pen = pen;
                        }
                    }
                }
            }
        }
        // 4. void_seg
        for (const auto &vs : g.pending_void_segs) {
            double ax = vs.ax * 10.0, ay = vs.ay * 10.0;
            double bx = vs.bx * 10.0, by = vs.by * 10.0, r = vs.r * 10.0;
            int iy0 = max(ys, int(floor(min(ay, by) - r)));
            int iy1 = min(ye - 1, int(ceil(max(ay, by) + r)));
            if (iy0 > iy1) continue;
            int ix0 = max(0, int(floor(min(ax, bx) - r)));
            int ix1 = min(W - 1, int(ceil(max(ax, bx) + r)));
            double dx = bx - ax, dy = by - ay, len2 = dx * dx + dy * dy + 1e-9;
            const bool all_sig = (vs.layer == -1) || (NL == 2 && vs.layer == 2);
            uint16_t pen = uint16_t(clamp(vs.penalty, 0, 65535));
            for (int y = iy0; y <= iy1; ++y) {
                for (int x = ix0; x <= ix1; ++x) {
                    double t = clamp(((x - ax) * dx + (y - ay) * dy) / len2, 0.0, 1.0);
                    if (hypot(x - ax - t * dx, y - ay - t * dy) <= r) {
                        for (int z = 0; z < NL; ++z) {
                            if (all_sig || vs.layer == z) {
                                auto &c = g.base[x + W * y + z * N];
                                if (pen > c.void_pen) c.void_pen = pen;
                            }
                        }
                    }
                }
            }
        }
        // 5. void_poly
        for (size_t pi = 0; pi < g.pending_void_polys.size(); ++pi) {
            const auto &bb = pboxes[pi];
            int iy0 = max(ys, bb.iy0), iy1 = min(ye - 1, bb.iy1);
            if (iy0 > iy1) continue;
            const auto &vp = g.pending_void_polys[pi];
            const bool all_sig = (vp.layer == -1) || (NL == 2 && vp.layer == 2);
            uint16_t pen = uint16_t(clamp(vp.penalty, 0, 65535));
            for (int y = iy0; y <= iy1; ++y) {
                for (int x = bb.ix0; x <= bb.ix1; ++x) {
                    if (point_in_poly(double(x), double(y), vp.pts)) {
                        for (int z = 0; z < NL; ++z) {
                            if (all_sig || vp.layer == z) {
                                auto &c = g.base[x + W * y + z * N];
                                if (pen > c.void_pen) c.void_pen = pen;
                            }
                        }
                    }
                }
            }
        }
        // 6. Fixed obstacles (pads, vias, support traces)
        for (const auto &pf : g.pending_fixed) {
            double ax = pf.ax * 10.0, ay = pf.ay * 10.0;
            double bx = pf.bx * 10.0, by = pf.by * 10.0, r = pf.r * 10.0;
            int iy0 = max(ys, int(floor(min(ay, by) - r - 5.0)));
            int iy1 = min(ye - 1, int(ceil(max(ay, by) + r + 5.0)));
            if (iy0 > iy1) continue;
            int ix0 = max(0, int(floor(min(ax, bx) - r - 5.0)));
            int ix1 = min(W - 1, int(ceil(max(ax, bx) + r + 5.0)));
            double dx = bx - ax, dy = by - ay, len2 = dx * dx + dy * dy + 1e-9;
            const bool is_all_layers = (pf.layer == -1) || (NL == 2 && pf.layer == 2);
            const bool is_via_only = (pf.layer == -2) || (NL == 2 && pf.layer == 3);
            for (int y = iy0; y <= iy1; ++y) {
                for (int x = ix0; x <= ix1; ++x) {
                    int b = x + W * y;
                    double t = clamp(((x - ax) * dx + (y - ay) * dy) / len2, 0.0, 1.0);
                    double d = hypot(x - ax - t * dx, y - ay - t * dy) - r;
                    if (d < (is_all_layers ? 3.02 : 3.04)) {
                        g.base[g.via_idx(b)].block(-1);
                    }
                    if (is_via_only) continue;
                    double gap = (g.base[b].neck ? 0.44 : 0.70) + (is_all_layers ? 1.00 : 0.90);
                    if (d < gap - 1e-6) {
                        if (is_all_layers) {
                            for (int z = 0; z < NL; ++z) g.base[b + z * N].block(pf.owner);
                        } else if (pf.layer >= 0 && pf.layer < NL) {
                            g.base[b + pf.layer * N].block(pf.owner);
                        }
                    }
                }
            }
        }
    };

    if (threads <= 1) {
        stripe_fn(0, g.H);
    } else {
        int eff_t = min(threads, g.H);
        vector<thread> pool;
        pool.reserve(eff_t);
        for (int t = 0; t < eff_t; ++t) {
            int ys = (g.H * t) / eff_t;
            int ye = (g.H * (t + 1)) / eff_t;
            pool.emplace_back(stripe_fn, ys, ye);
        }
        for (auto &th : pool) th.join();
    }
    return ms_since(t0);
}

static uint64_t base_checksum(const BaseGrid &g) {
    uint64_t h = 14695981039346656037ULL;
    for (const auto &c : g.base) {
        h ^= uint64_t(uint32_t(c.owner)); h *= 1099511628211ULL;
        h ^= uint64_t(c.void_pen); h *= 1099511628211ULL;
        h ^= uint64_t(c.neck); h *= 1099511628211ULL;
    }
    return h;
}

// Per-thread A* scratchpad (compact 16 B CompactNode + generation counters -> ZERO std::fill!)
struct WorkerScratch {
    vector<CompactNode> astar;
    vector<uint32_t> targets;
    vector<vector<Item>> bucket;
    vector<int> touched;
    uint32_t search_id = 0;
    int64_t explored = 0;

    explicit WorkerScratch(int ln) : astar(size_t(ln)), targets(size_t(ln), 0), bucket(MAXC) {}
    size_t bytes() const {
        return astar.size() * sizeof(CompactNode) + targets.size() * sizeof(uint32_t) +
               bucket.size() * sizeof(vector<Item>) + touched.capacity() * sizeof(int);
    }
};

struct NetState {
    vector<Path> paths;
};

struct RouteParams {
    int pressure = 14, via_cost = 420, bend_cost = 22, spread_cost = 3;
    int open_r2 = 6;
    bool strict = false, mode_compact = true;
};

static void stamp_path(const BaseGrid &g, vector<DynCell> &dyn, const Path &path, int sign, int open_r2) {
    const int W = g.W, H = g.H, N = g.N, NL = g.NLAYERS;
    const int open_trace_r2 = max(4, open_r2);
    const int via_busy_open = (open_r2 > 6) ? max(16, open_r2 + 2) : 12;
    const int hole_open = 12;
    for (size_t j = 0; j < path.size(); ++j) {
        int i = path[j];
        int bx = g.X(i), by = g.Y(i), bz = g.layer_of(i);
        bool hole = j > 0 && g.is_jump(path[j - 1], i);
        bool i_neck = g.base[i].neck != 0;
        int soft_r = i_neck ? 8 : max(19, open_r2 + 9);
        for (const auto &off : g.disk) {
            int qx = bx + off.dx, qy = by + off.dy;
            if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
            int q = qx + W * qy + N * bz;
            int r = off.r2;
            bool either_neck = i_neck || (g.base[q].neck != 0);
            if (r < (either_neck ? 4 : open_trace_r2)) dyn[q].busy = int16_t(dyn[q].busy + sign);
            if (r < soft_r) dyn[q].soft = int16_t(dyn[q].soft + sign);
            if (r < (either_neck ? 12 : via_busy_open)) {
                int vi = g.via_idx(q);
                dyn[vi].busy = int16_t(dyn[vi].busy + sign);
            }
            if (hole) {
                if (r < (either_neck ? 12 : hole_open)) {
                    int base_xy = q % N;
                    for (int z = 0; z < NL; ++z)
                        dyn[base_xy + z * N].busy = int16_t(dyn[base_xy + z * N].busy + sign);
                }
                if (r < 25) {
                    int vi = g.via_idx(q);
                    dyn[vi].busy = int16_t(dyn[vi].busy + sign);
                }
            }
        }
    }
}

static void stamp_paths(const BaseGrid &g, vector<DynCell> &dyn, const vector<Path> &paths, int sign, int open_r2) {
    for (const auto &p : paths) stamp_path(g, dyn, p, sign, open_r2);
}

// Thread-safe read-only A* over (g.base, dyn) using thread-local WorkerScratch
static Path connect_nodes_par(const BaseGrid &g, const vector<DynCell> &dyn,
                              WorkerScratch &ws, const NetDef &net,
                              const Path &roots, int goal, const RouteParams &rp) {
    ++ws.search_id;
    const uint32_t sid = ws.search_id;
    const int W = g.W, H = g.H, N = g.N, NL = g.NLAYERS, M = g.MARGIN;
    const bool invert = (!net.pins.empty() && goal == net.pins[0] && rp.mode_compact);
    const int focus = invert ? roots.front() : goal;
    if (invert) {
        for (int r : roots) ws.targets[r] = sid;
    } else {
        ws.targets[goal] = sid;
    }

    int low = MAXC, high = 0;
    for (int k : ws.touched) ws.bucket[k].clear();
    ws.touched.clear();

    auto push = [&](int cell, int cg, int prev_st, uint8_t dir) {
        CompactNode &nd = ws.astar[cell];
        if (nd.seen == sid && nd.dist <= cg) return;
        nd = {sid, cg, prev_st, dir, 0, 0};
        int est = g.octile(cell, focus) + (!invert && g.is_jump(cell, goal) ? rp.via_cost : 0);
        int h_tot = est + (rp.strict ? 0 : est / 5);
        int key = clamp(cg + h_tot, 0, MAXC - 1);
        if (ws.bucket[key].empty()) ws.touched.push_back(key);
        ws.bucket[key].push_back({cell, cg});
        if (key < low) low = key;
        if (key > high) high = key;
    };

    if (invert) {
        push(goal, 0, -1, 8);
    } else {
        for (int r : roots) push(r, 0, -1, 8);
    }

    static constexpr int DX[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static constexpr int DY[8] = {0, 1, 1, 1, 0, -1, -1, -1};

    while (low <= high) {
        auto &bkt = ws.bucket[low];
        if (bkt.empty()) { ++low; continue; }
        auto [i, cg] = bkt.back();
        bkt.pop_back();
        CompactNode &a = ws.astar[i];
        if (a.dist != cg || (a.seen == sid && a.closed)) continue;
        if (ws.targets[i] == sid) {
            Path ans;
            int cur = i;
            while (cur >= 0) { ans.push_back(cur); cur = ws.astar[cur].prev; }
            if (!invert) reverse(ans.begin(), ans.end());
            return ans;
        }
        a.closed = 1;
        ++ws.explored;

        const int ix = g.X(i), iy = g.Y(i), iz = g.layer_of(i);
        const bool out_soft = g.has_global_soft_box && !g.global_soft_box.contains(ix, iy);
        const int adir = a.dir;
        for (int d = 0; d < 8; ++d) {
            int nx = ix + DX[d], ny = iy + DY[d];
            if (nx < M || nx >= W - M || ny < M || ny >= H - M) continue;
            int q = nx + W * ny + N * iz;
            if (ws.astar[q].seen == sid && ws.astar[q].closed) continue;
            const BaseCell &bc = g.base[q];
            const DynCell &dc = dyn[q];
            if ((bc.owner && bc.owner != net.id) || (dc.busy && rp.strict)) continue;
            int cost = (d & 1) ? 14 : 10;
            if (bc.void_pen) cost += bc.void_pen;
            if (adir != 8 && d != adir) {
                int dif = abs(adir - d);
                if (dif > 2 && dif < 6) cost += 400;
                cost += rp.bend_cost + ((dif == 2 || dif == 6) ? (rp.strict ? 650 : 85) : 0);
            }
            if (rp.mode_compact && out_soft) cost += g.global_out_penalty;
            if (dc.busy) cost += rp.pressure;
            if (!rp.strict) cost += dc.hist;
            if (dc.soft && !bc.neck) cost += rp.spread_cost;
            if (rp.mode_compact && rp.strict && dc.soft) cost += min(40, 2 * int(dc.soft));
            push(q, cg + cost, i, uint8_t(d));
        }
        const int vi = g.via_idx(i);
        const BaseCell &vbc = g.base[vi];
        const DynCell &vdc = dyn[vi];
        if ((!vbc.owner || vbc.owner == net.id) && !(vdc.busy && rp.strict)) {
            int dcost = rp.via_cost + (rp.mode_compact && out_soft ? g.global_out_penalty : 0);
            if (vdc.busy) dcost += rp.pressure * 5;
            if (!rp.strict) dcost += vdc.hist;
            for (int nz = 0; nz < NL; ++nz) {
                if (nz == iz) continue;
                int q = ix + W * iy + N * nz;
                if (ws.astar[q].seen == sid && ws.astar[q].closed) continue;
                if ((g.base[q].owner && g.base[q].owner != net.id) || (dyn[q].busy && rp.strict)) continue;
                push(q, cg + dcost, i, 8);
            }
        }
    }
    return {};
}

static vector<Path> route_net_readonly(const BaseGrid &g, const vector<DynCell> &dyn,
                                       WorkerScratch &ws, const NetDef &s, const RouteParams &rp) {
    vector<Path> out;
    if (s.pins.size() == 2) {
        Path p = connect_nodes_par(g, dyn, ws, s, Path{s.pins[1]}, s.pins[0], rp);
        if (!p.empty()) out.push_back(move(p));
        return out;
    }
    int last_pin = int(s.pins.size()) - 1;
    for (int j = last_pin - 1; j >= 0; --j) {
        Path roots{s.pins[j + 1]};
        if (!out.empty()) {
            const auto &before = out.back();
            int dist = 0;
            for (int k = int(before.size()) - 2; k >= 0; --k) {
                dist += g.octile(before[k], before[k + 1]);
                if (dist > 160 || g.dist2_2d(before[k], s.pins[j + 1]) > 256) break;
                if (int(roots.size()) >= 64) break;
                roots.push_back(before[k]);
            }
        }
        Path p = connect_nodes_par(g, dyn, ws, s, roots, s.pins[j], rp);
        if (p.empty()) return {};
        out.push_back(move(p));
    }
    return out;
}

static int net_conflicts(const BaseGrid &g, vector<DynCell> &dyn, const vector<Path> &paths, bool learn, int open_r2) {
    stamp_paths(g, dyn, paths, -1, open_r2);
    int n = 0;
    const int W = g.W, H = g.H, LN = g.LN;
    for (const auto &p : paths) {
        for (size_t k = 0; k < p.size(); ++k) {
            int i = p[k];
            auto penalize = [&](int q, int scale) {
                if (!dyn[q].busy) return;
                ++n;
                if (!learn) return;
                int bx = g.X(q), by = g.Y(q), bz = g.layer_of(q);
                for (const auto &off : g.disk) {
                    if (off.r2 > 16) continue;
                    int qx = bx + off.dx, qy = by + off.dy;
                    if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
                    if (q < LN) {
                        int qi = qx + W * qy + g.N * bz;
                        int add = scale * (off.r2 == 0 ? 34 : (off.r2 <= 2 ? 12 : 3));
                        dyn[qi].hist = uint16_t(min(2500, int(dyn[qi].hist) + add));
                        int vi = g.via_idx(qi);
                        dyn[vi].hist = uint16_t(min(2500, int(dyn[vi].hist) + 20));
                    } else {
                        int vi = LN + qx + W * qy;
                        dyn[vi].hist = uint16_t(min(2500, int(dyn[vi].hist) + 20 * scale));
                    }
                }
            };
            penalize(i, 1);
            if (k > 0 && g.is_jump(i, p[k - 1])) penalize(g.via_idx(i), 5);
        }
    }
    stamp_paths(g, dyn, paths, 1, open_r2);
    return n;
}

// Build per-layer 1.0 mm (10-cell) tile footprints dilated by 0.5 mm (5 cells) and Welsh-Powell color
static vector<vector<int>> color_wavefront_batches(const BaseGrid &g, const vector<NetState> &states,
                                                   const vector<int> &active_nets,
                                                   int tile_cells = 10, int halo_cells = 5) {
    const int m = int(active_nets.size());
    if (m == 0) return {};
    const int TW = (g.W + tile_cells - 1) / tile_cells;
    const int TH = (g.H + tile_cells - 1) / tile_cells;
    vector<vector<uint32_t>> tiles(m);
    for (int a = 0; a < m; ++a) {
        const auto &paths = states[active_nets[a]].paths;
        auto &tl = tiles[a];
        if (paths.empty()) {
            // Fallback: full pin-BBox tiles
            int x0 = g.W, y0 = g.H, x1 = 0, y1 = 0;
            for (int p : g.nets[active_nets[a]].pins) {
                x0 = min(x0, g.X(p)); y0 = min(y0, g.Y(p));
                x1 = max(x1, g.X(p)); y1 = max(y1, g.Y(p));
            }
            for (int z = 0; z < g.NLAYERS; ++z) {
                for (int ty = max(0, (y0 - halo_cells) / tile_cells); ty <= min(TH - 1, (y1 + halo_cells) / tile_cells); ++ty)
                    for (int tx = max(0, (x0 - halo_cells) / tile_cells); tx <= min(TW - 1, (x1 + halo_cells) / tile_cells); ++tx)
                        tl.push_back(uint32_t((z * TH + ty) * TW + tx));
            }
        } else {
            for (const auto &p : paths) {
                for (size_t j = 0; j < p.size(); j += 2) {
                    int c = p[j];
                    int x = g.X(c), y = g.Y(c), z = g.layer_of(c);
                    int tx0 = max(0, (x - halo_cells) / tile_cells);
                    int tx1 = min(TW - 1, (x + halo_cells) / tile_cells);
                    int ty0 = max(0, (y - halo_cells) / tile_cells);
                    int ty1 = min(TH - 1, (y + halo_cells) / tile_cells);
                    for (int ty = ty0; ty <= ty1; ++ty)
                        for (int tx = tx0; tx <= tx1; ++tx)
                            tl.push_back(uint32_t((z * TH + ty) * TW + tx));
                }
            }
        }
        sort(tl.begin(), tl.end());
        tl.erase(unique(tl.begin(), tl.end()), tl.end());
    }

    // Build tile -> nets inverted index (fast O(sum |tiles|))
    unordered_map<uint32_t, vector<int>> inv;
    for (int a = 0; a < m; ++a)
        for (uint32_t t : tiles[a]) inv[t].push_back(a);

    vector<vector<int>> adj(m);
    for (const auto &[t, lst] : inv) {
        if (lst.size() > 64) continue;  // safety guard against giant empty-init tile
        for (size_t i = 0; i < lst.size(); ++i)
            for (size_t j = i + 1; j < lst.size(); ++j) {
                adj[lst[i]].push_back(lst[j]);
                adj[lst[j]].push_back(lst[i]);
            }
    }
    for (int a = 0; a < m; ++a) {
        sort(adj[a].begin(), adj[a].end());
        adj[a].erase(unique(adj[a].begin(), adj[a].end()), adj[a].end());
    }
    // Also mark exact giant-tile overlaps for correctness
    if (states[active_nets[0]].paths.empty()) {
        for (int a = 0; a < m; ++a)
            for (int b = a + 1; b < m; ++b) {
                size_t i = 0, j = 0;
                while (i < tiles[a].size() && j < tiles[b].size()) {
                    if (tiles[a][i] == tiles[b][j]) { adj[a].push_back(b); adj[b].push_back(a); break; }
                    if (tiles[a][i] < tiles[b][j]) ++i; else ++j;
                }
            }
    }

    vector<int> order(m);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return adj[a].size() > adj[b].size(); });
    vector<int> color(m, -1);
    vector<vector<int>> batches;
    for (int u : order) {
        uint64_t used_lo = 0;
        vector<int> used_hi;
        for (int v : adj[u]) {
            int c = color[v];
            if (c >= 0) {
                if (c < 64) used_lo |= (1ULL << c);
                else used_hi.push_back(c);
            }
        }
        int c = 0;
        while ((c < 64 && (used_lo & (1ULL << c))) ||
               (c >= 64 && find(used_hi.begin(), used_hi.end(), c) != used_hi.end())) ++c;
        color[u] = c;
        if (int(batches.size()) <= c) batches.emplace_back();
        batches[c].push_back(active_nets[u]);
    }
    return batches;
}

struct RunResult {
    int seed = 1;
    int final_conflicts = 0;
    int final_nc = 0;
    int iters_done = 0;
    int64_t total_exp = 0;
    double total_ms = 0.0;
    double color_ms = 0.0;
    double astar_ms = 0.0;
    double commit_ms = 0.0;
    int total_colors = 0;
    double avg_batch = 0.0;
    bool cancelled = false;
};

static RunResult run_pathfinder(const BaseGrid &g, int seed, int max_iters, int threads,
                                bool wavefront, atomic<bool> *cancel_flag = nullptr,
                                int target_via = 420, int sep = 6) {
    auto t_start = Clock::now();
    RunResult rr;
    rr.seed = seed;
    vector<DynCell> dyn(g.base.size(), DynCell{});
    vector<NetState> states(g.nets.size());
    mt19937 rng(seed);
    vector<int> order(g.nets.size());
    iota(order.begin(), order.end(), 0);

    // Pre-allocate thread-local scratchpads once (reused across all iterations!)
    const int eff_t = max(1, threads);
    vector<WorkerScratch> scratches;
    scratches.reserve(eff_t);
    for (int t = 0; t < eff_t; ++t) scratches.emplace_back(g.LN);

    int wave_count = 0, wave_nets = 0;
    for (int iter = 0; iter < max_iters; ++iter) {
        if (cancel_flag && cancel_flag->load(memory_order_acquire)) {
            rr.cancelled = true;
            break;
        }
        RouteParams rp;
        rp.pressure = min(2000, 14 + iter * 6 + max(0, iter - 20) * 36);
        rp.via_cost = (iter > 18 ? target_via : max(120, target_via / 2));
        rp.spread_cost = min(3, sep);
        rp.bend_cost = 22;
        rp.open_r2 = g.open_r2;
        rp.strict = false;
        rp.mode_compact = true;

        if (!wavefront || iter == 0) {
            // Sequential baseline (and iter 0 warm start for actual-path coloring)
            shuffle(order.begin(), order.end(), rng);
            auto ta = Clock::now();
            for (int k : order) {
                if (cancel_flag && cancel_flag->load(memory_order_acquire)) { rr.cancelled = true; break; }
                if (iter > 0 && !states[k].paths.empty() && net_conflicts(g, dyn, states[k].paths, false, g.open_r2) == 0 && (iter % 8))
                    continue;
                if (!states[k].paths.empty()) stamp_paths(g, dyn, states[k].paths, -1, g.open_r2);
                auto np = route_net_readonly(g, dyn, scratches[0], g.nets[k], rp);
                if (!np.empty()) states[k].paths = move(np);
                stamp_paths(g, dyn, states[k].paths, 1, g.open_r2);
            }
            rr.astar_ms += ms_since(ta);
        } else {
            // Actual-Path-Tile Conflict-Graph Coloring Wavefront Pathfinder!
            vector<int> active;
            for (int k = 0; k < int(g.nets.size()); ++k) {
                if (states[k].paths.empty() || (iter % 8 == 0) ||
                    net_conflicts(g, dyn, states[k].paths, false, g.open_r2) > 0) {
                    active.push_back(k);
                }
            }
            auto tc = Clock::now();
            auto batches = color_wavefront_batches(g, states, active, 10, 5);
            rr.color_ms += ms_since(tc);
            wave_count += int(batches.size());
            wave_nets += int(active.size());

            for (auto &batch : batches) {
                if (cancel_flag && cancel_flag->load(memory_order_acquire)) { rr.cancelled = true; break; }
                // 1. Deterministic unstamp of entire disjoint color wave (read-only cells during wave!)
                auto tcm = Clock::now();
                for (int k : batch) {
                    if (!states[k].paths.empty()) stamp_paths(g, dyn, states[k].paths, -1, g.open_r2);
                }
                rr.commit_ms += ms_since(tcm);

                // 2. Concurrent lock-free A* routing over read-only (g.base, dyn)
                auto ta = Clock::now();
                vector<vector<Path>> proposals(batch.size());
                if (eff_t == 1 || batch.size() == 1) {
                    for (size_t i = 0; i < batch.size(); ++i)
                        proposals[i] = route_net_readonly(g, dyn, scratches[0], g.nets[batch[i]], rp);
                } else {
                    const int use_t = min(eff_t, int(batch.size()));
                    atomic<size_t> next_i{0};
                    vector<thread> pool;
                    pool.reserve(use_t);
                    for (int t = 0; t < use_t; ++t) {
                        pool.emplace_back([&, t]() {
                            for (;;) {
                                size_t i = next_i.fetch_add(1, memory_order_relaxed);
                                if (i >= batch.size()) break;
                                proposals[i] = route_net_readonly(g, dyn, scratches[t], g.nets[batch[i]], rp);
                            }
                        });
                    }
                    for (auto &th : pool) th.join();
                }
                rr.astar_ms += ms_since(ta);

                // 3. Deterministic reduction commit in fixed order
                tcm = Clock::now();
                for (size_t i = 0; i < batch.size(); ++i) {
                    int k = batch[i];
                    if (!proposals[i].empty()) states[k].paths = move(proposals[i]);
                    stamp_paths(g, dyn, states[k].paths, 1, g.open_r2);
                }
                rr.commit_ms += ms_since(tcm);
            }
        }

        if (rr.cancelled) break;
        int nc = 0, total = 0;
        for (int k = 0; k < int(g.nets.size()); ++k) {
            if (states[k].paths.empty()) { ++nc; continue; }
            int c = net_conflicts(g, dyn, states[k].paths, true, g.open_r2);
            if (c > 0) ++nc;
            total += c;
        }
        rr.final_nc = nc;
        rr.final_conflicts = total;
        rr.iters_done = iter + 1;
        if (nc == 0 && total == 0) {
            if (cancel_flag) cancel_flag->store(true, memory_order_release);
            break;
        }
    }
    for (const auto &ws : scratches) rr.total_exp += ws.explored;
    rr.total_colors = wave_count;
    rr.avg_batch = wave_count > 0 ? double(wave_nets) / double(wave_count) : 0.0;
    rr.total_ms = ms_since(t_start);
    return rr;
}

static string get_arg(int argc, char **argv, const string &flag, const string &def = "") {
    for (int i = 1; i + 1 < argc; ++i)
        if (string(argv[i]) == flag) return argv[i + 1];
    return def;
}

int main(int argc, char **argv) {
    string board_file = get_arg(argc, argv, "--board");
    string action = get_arg(argc, argv, "--action", "all");
    int max_iters = stoi(get_arg(argc, argv, "--iters", "4"));
    int threads = stoi(get_arg(argc, argv, "--threads", "4"));
    if (board_file.empty()) {
        cerr << "Usage: --board FILE --action raster|wavefront|portfolio|footprint|all [--iters N] [--threads T]\n";
        return 2;
    }

    BaseGrid g;
    double t_parse = parse_board_file(g, board_file);
    cout << fixed << setprecision(2);
    cout << "BOARD " << board_file << " grid=" << g.W << "x" << g.H << "x" << g.NLAYERS
         << " (N=" << g.N << ", LN=" << g.LN << ") nets=" << g.nets.size()
         << " fixed=" << g.pending_fixed.size() << " vpoly=" << g.pending_void_polys.size()
         << " vseg=" << g.pending_void_segs.size() << " parse_ms=" << t_parse << "\n";

    // Cache footprint breakdown (Spark N1X: 25.6 MB L2 total, 24.5 MB L3 shared)
    const size_t total_cells = size_t(g.NLAYERS + 1) * size_t(g.N);
    const double orig_cells_mb = total_cells * sizeof(OrigCell) / (1024.0 * 1024.0);
    const double orig_node_mb = size_t(g.LN) * sizeof(OrigNode) / (1024.0 * 1024.0);
    const double base_mb = total_cells * sizeof(BaseCell) / (1024.0 * 1024.0);
    const double dyn_mb = total_cells * sizeof(DynCell) / (1024.0 * 1024.0);
    WorkerScratch tmp_ws(g.LN);
    const double ws_mb = tmp_ws.bytes() / (1024.0 * 1024.0);
    cout << "FOOTPRINT sizeof(OrigCell)=" << sizeof(OrigCell) << "B sizeof(OrigNode)=" << sizeof(OrigNode)
         << "B sizeof(BaseCell)=" << sizeof(BaseCell) << "B sizeof(DynCell)=" << sizeof(DynCell)
         << "B sizeof(CompactNode)=" << sizeof(CompactNode) << "B\n";
    cout << "  Orig_1proc=" << (orig_cells_mb + orig_node_mb) << "MB (cells=" << orig_cells_mb
         << "MB, astar=" << orig_node_mb << "MB)"
         << " | Par_shared_base=" << base_mb << "MB + dyn=" << dyn_mb << "MB + worker_scratch=" << ws_mb
         << "MB (astar=" << (size_t(g.LN)*sizeof(CompactNode)/1048576.0)
         << "MB, targets=" << (size_t(g.LN)*4/1048576.0)
         << "MB, buckets=" << (tmp_ws.bucket.size() * sizeof(vector<Item>) / 1048576.0) << "MB)\n";

    // 1. Parallel Y-stripe rasterization
    if (action == "raster" || action == "all") {
        uint64_t ref_ck = 0;
        double t1 = 0.0;
        for (int tc : {1, 2, 4}) {
            if (tc > threads && tc > 1) continue;
            // Best of 3 quick bursts
            double best = 1e9;
            for (int r = 0; r < 3; ++r) {
                double ms = rasterize_base_grid(g, tc);
                best = min(best, ms);
                uint64_t ck = base_checksum(g);
                if (tc == 1 && r == 0) { ref_ck = ck; }
                else if (ck != ref_ck) { cerr << "CHECKSUM MISMATCH at T=" << tc << "\n"; return 1; }
            }
            if (tc == 1) t1 = best;
            cout << "RASTER T=" << tc << " best_ms=" << best << " speedup=" << (t1 / best)
                 << "x checksum=OK (" << hex << ref_ck << dec << ")\n";
        }
    } else {
        rasterize_base_grid(g, min(threads, 4));
    }

    // 2. Wavefront Pathfinder
    if (action == "wavefront" || action == "all") {
        double seq_ms = 0.0;
        auto r_seq = run_pathfinder(g, 1, max_iters, 1, false);
        seq_ms = r_seq.total_ms;
        cout << "PF_SEQ T=1 iters=" << r_seq.iters_done << " total_ms=" << r_seq.total_ms
             << " astar_ms=" << r_seq.astar_ms << " exp=" << r_seq.total_exp
             << " Mexp/s=" << (r_seq.total_exp / (r_seq.astar_ms * 1000.0))
             << " nc=" << r_seq.final_nc << " conf=" << r_seq.final_conflicts << "\n";
        for (int tc : {2, 4}) {
            if (tc > threads) continue;
            auto rw = run_pathfinder(g, 1, max_iters, tc, true);
            cout << "PF_WAVE T=" << tc << " iters=" << rw.iters_done << " total_ms=" << rw.total_ms
                 << " speedup=" << (seq_ms / rw.total_ms) << "x"
                 << " (color=" << rw.color_ms << "ms astar=" << rw.astar_ms
                 << "ms commit=" << rw.commit_ms << "ms)"
                 << " colors=" << rw.total_colors << " avg_batch=" << rw.avg_batch
                 << " exp=" << rw.total_exp << " Mexp/s=" << (rw.total_exp / (rw.astar_ms * 1000.0))
                 << " nc=" << rw.final_nc << " conf=" << rw.final_conflicts << "\n";
        }
    }

    // 3. Portfolio multi-seed speculative racing (shared read-only BaseGrid!)
    if (action == "portfolio" || action == "all") {
        const vector<int> seeds = {1, 7, 19, 31};
        const int n_race = min(threads, int(seeds.size()));
        // Sequential cost for n_race seeds (same fixed iter cap)
        double seq_sum = 0.0;
        for (int i = 0; i < n_race; ++i) {
            auto r = run_pathfinder(g, seeds[i], max_iters, 1, false);
            seq_sum += r.total_ms;
        }
        // Concurrent portfolio race sharing ONE immutable BaseGrid
        auto tp0 = Clock::now();
        atomic<bool> solved{false};
        vector<RunResult> pres(n_race);
        vector<thread> pool;
        for (int i = 0; i < n_race; ++i) {
            pool.emplace_back([&, i]() {
                pres[i] = run_pathfinder(g, seeds[i], max_iters, 1, false, &solved);
            });
        }
        for (auto &th : pool) th.join();
        double port_ms = ms_since(tp0);
        int best_c = 1e9, best_s = -1;
        for (const auto &r : pres) {
            if (r.final_conflicts < best_c) { best_c = r.final_conflicts; best_s = r.seed; }
        }
        double port_mem_mb = base_mb + n_race * (dyn_mb + ws_mb);
        double proc_mem_mb = n_race * (orig_cells_mb + orig_node_mb);
        cout << "PORTFOLIO K=" << n_race << " seq_sum_ms=" << seq_sum << " port_ms=" << port_ms
             << " speedup=" << (seq_sum / port_ms) << "x best_seed=" << best_s
             << " best_conf=" << best_c
             << " shared_mem=" << port_mem_mb << "MB vs multiproc_mem=" << proc_mem_mb << "MB"
             << " (saving=" << (100.0 * (1.0 - port_mem_mb / proc_mem_mb)) << "%)\n";
    }
    return 0;
}
