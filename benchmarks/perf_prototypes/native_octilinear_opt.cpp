// Pillar 1 V2 Prototype: native_octilinear_opt2.cpp
// Key insight from V1 profiling on NVIDIA RTX Spark N1X (24.5 MB L3):
//   Pure 6-array SoA sped up Zynq-7020 by 1.56x (3.04 -> 4.66 Mexp/s, RSS 186 -> 133 MB),
//   but random 8-dir A* neighbor probes incurred up to 6 separate cache-line loads per cell!
// V2 upgrades to cache-line-aligned HOT/COLD packed structs (AoSoA spirit):
//   1. alignas(8) CellHot (8 B/cell = 3x smaller than 24B baseline, 1 SINGLE cache-line load!):
//        int16_t  owner;           // 2B
//        uint8_t  busy;            // 1B
//        uint8_t  soft;            // 1B
//        uint16_t hist;            // 2B (sparse dirty_hist decay)
//        uint16_t spen_flags;      // 2B (bits 0..13 = prebaked static pen, bit14=out_soft, bit15=neck)
//      On Zynq-7020 (3*720*640 = 1.38M cells): CellHot = ONLY 10.5 MB (fits INSIDE 24.5 MB L3!)
//      On Kintex-7 (3*1080*800 = 2.59M cells): CellHot = ONLY 19.8 MB (fits INSIDE 24.5 MB L3!)
//   2. alignas(8) AStarHot (8 B/state, gen+dist in SAME 64B cache line!):
//        uint32_t gen;             // < open_id unseen, == open_id open, == done_id closed
//        int32_t  dist;
//      Separate cold arrays:
//        uint32_t a_prev_dir[];    // 4B packed (28b prev | 4b dir) — only read on backtrack!
//        int32_t  a_last_via[];    // 4B — lazy alloc ONLY when min_via_dist2 > 0!
//   3. Division-free pop loop (`while (i >= ln) { i -= ln; ++cur_j; }`, zero udiv in hot loop!)
//   4. Contiguous arena Dial PQ (flat vector + bucket_head[MAXC], zero 80K std::vector objects)
//   5. Prefetch next popped bucket's CellHot/AStarHot? Kept clean portable C++17.
//   6. Banded disk stamping, sparse dirty_hist, 2D spatial hash neighborhood, flat BFS arena,
//      buffered dirty-only save_routes().

#define NOMINMAX
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <malloc.h>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

using namespace std;

static constexpr int INF_COST = 100000000;
static constexpr int MAXC = 80000;
static constexpr uint16_t SPEN_MASK = 0x3FFFu;
static constexpr uint16_t BIT_OUT_SOFT = 0x4000u;
static constexpr uint16_t BIT_NECK = 0x8000u;

struct alignas(8) CellHot {
    int16_t owner;
    uint8_t busy;
    uint8_t soft;
    uint16_t hist;
    uint16_t spen_flags;  // low 14 bits: prebaked static penalty, bit14: out_soft, bit15: neck
};
static_assert(sizeof(CellHot) == 8, "CellHot must be 8 bytes");

struct alignas(8) AStarHot {
    uint32_t gen;
    int32_t dist;
};
static_assert(sizeof(AStarHot) == 8, "AStarHot must be 8 bytes");

static inline void* aligned64_alloc(size_t bytes) {
    if (bytes == 0) bytes = 64;
    size_t padded = (bytes + 63u) & ~size_t(63u);
#if defined(_WIN32)
    void* p = _aligned_malloc(padded, 64);
    if (!p) throw bad_alloc();
    memset(p, 0, padded);
    return p;
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, padded) != 0) throw bad_alloc();
    memset(p, 0, padded);
    return p;
#endif
}
static inline void aligned64_free(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t cap = 0;
    size_t len = 0;
    ~AlignedBuf() { aligned64_free(ptr); }
    void assign_zero(size_t n) {
        if (n > cap) {
            aligned64_free(ptr);
            ptr = static_cast<T*>(aligned64_alloc(n * sizeof(T)));
            cap = n;
        } else if (n > 0) {
            memset(ptr, 0, n * sizeof(T));
        }
        len = n;
    }
    void ensure_zero_grow(size_t n) {
        if (n <= len) return;
        if (n > cap) {
            T* np = static_cast<T*>(aligned64_alloc(n * sizeof(T)));
            if (ptr && len > 0) memcpy(np, ptr, len * sizeof(T));
            aligned64_free(ptr);
            ptr = np;
            cap = n;
        } else {
            memset(ptr + len, 0, (n - len) * sizeof(T));
        }
        len = n;
    }
    inline T& operator[](size_t i) { return ptr[i]; }
    inline const T& operator[](size_t i) const { return ptr[i]; }
    size_t bytes() const { return cap * sizeof(T); }
};

struct Prof {
    double t_init_ms = 0, t_astar_ms = 0, t_stamp_ms = 0, t_conflict_ms = 0;
    double t_bfs_ms = 0, t_refine_ms = 0, t_save_ms = 0;
    long long total_exp = 0, astar_calls = 0, stamp_calls = 0, hist_decay_ops = 0;
    int save_writes = 0;
};
static Prof g_prof;
static bool g_profile = false;
static bool g_save_every_iter = false;
using SteadyClock = chrono::steady_clock;
static inline double ms_since(SteadyClock::time_point t0) {
    return chrono::duration<double, milli>(SteadyClock::now() - t0).count();
}

static int W = 720, H = 640, N = 720 * 640, NLAYERS = 2, LN = 2 * 720 * 640, TOTAL_CELLS = 3 * 720 * 640, MARGIN = 12;
static int DIRS[8] = {0};
static constexpr int DX8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static constexpr int DY8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
static constexpr int STEP_COST8[8] = {10, 14, 10, 14, 10, 14, 10, 14};

inline int X_div(int i) { return i % W; }
inline int Y_div(int i) { return (i % N) / W; }
inline int layer_of(int i) { return i / N; }
inline int idx(int x, int y, int z) { return x + W * y + N * z; }
inline int via_idx(int i) { return LN + (i % N); }
inline bool is_jump(int a, int b) { return a / N != b / N; }
inline int octile_xy(int x0, int y0, int x1, int y1) {
    int dx = abs(x0 - x1), dy = abs(y0 - y1);
    return 10 * (dx > dy ? dx : dy) + 4 * (dx < dy ? dx : dy);
}
inline int octile(int i, int j) { return octile_xy(X_div(i), Y_div(i), X_div(j), Y_div(j)); }

static AlignedBuf<CellHot>  g_cells;      // 8 B/cell — SINGLE cache line per neighbor!
static AlignedBuf<uint16_t> g_void_pen;   // Cold exact void_pen (only read in init/score_net)
static AlignedBuf<AStarHot> a_hot;        // 8 B/state — gen + dist in SAME cache line!
static AlignedBuf<uint32_t> a_prev_dir;   // 4 B/state — cold write on relax
static AlignedBuf<int32_t>  a_last_via;   // 4 B/state — lazy alloc only if min_via_dist2 > 0
static AlignedBuf<uint32_t> g_targets;
static AlignedBuf<uint16_t> g_target_base_vias;
static AlignedBuf<uint32_t> g_self_soft_pen;
static AlignedBuf<uint8_t>  g_in_dirty_hist;
static vector<int32_t> g_dirty_hist;
static uint32_t self_soft_id = 0, astar_search_seq = 0, target_search_id = 0;

static inline void block_cell(int i, int n) {
    int16_t cur = g_cells[i].owner;
    g_cells[i].owner = (!cur || cur == int16_t(n)) ? int16_t(n) : int16_t(-1);
}
static inline void add_hist(int qi, int delta) {
    uint16_t h = g_cells[qi].hist;
    int nh = min(2500, int(h) + delta);
    if (h == 0 && nh > 0 && !g_in_dirty_hist[qi]) {
        g_in_dirty_hist[qi] = 1;
        g_dirty_hist.push_back(qi);
    }
    g_cells[qi].hist = uint16_t(nh);
}

static inline uint32_t pack_prev_dir(int32_t prev, int dir) {
    return (uint32_t(prev + 1) << 4) | uint32_t(dir & 0xF);
}
static inline int32_t unpack_prev(uint32_t pd) { return int32_t(pd >> 4) - 1; }
static inline int unpack_dir(uint32_t pd) { return int(pd & 0xF); }

struct PQNode { int32_t st, g, next; };
static AlignedBuf<int32_t> g_bucket_head;
static vector<PQNode> g_pq_arena;
static vector<int32_t> g_touched;
static inline void pq_init() {
    g_bucket_head.assign_zero(MAXC);
    for (int k = 0; k < MAXC; ++k) g_bucket_head[k] = -1;
    g_pq_arena.reserve(65536);
    g_touched.reserve(4096);
}
static inline void pq_reset() {
    for (int32_t k : g_touched) g_bucket_head[k] = -1;
    g_touched.clear();
    g_pq_arena.clear();
}
static inline void pq_push(int key, int32_t st, int32_t g, int& low, int& high) {
    int32_t head = g_bucket_head[key];
    if (head < 0) g_touched.push_back(key);
    int32_t ni = int32_t(g_pq_arena.size());
    g_pq_arena.push_back({st, g, head});
    g_bucket_head[key] = ni;
    if (key < low) low = key;
    if (key > high) high = key;
}

struct RectBox {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0, layer_pref = -1, penalty = 0;
    inline bool contains(int x, int y) const { return x >= x0 && x <= x1 && y >= y0 && y <= y1; }
};
struct HubPt { int x = 0, y = 0, z = 0; };
using Path = vector<int>;
struct Net {
    int id = 0; string name; int is_pair = 0, is_data = 0; bool locked = false;
    Path pins; vector<Path> paths; vector<RectBox> corridors; vector<HubPt> hubs;
    bool has_corridor = false;
    int bb_x0 = 0, bb_y0 = 0, bb_x1 = 0, bb_y1 = 0; bool bb_valid = false;
    inline bool data() const { return is_data != 0; }
    void refresh_bbox() {
        if (paths.empty()) { bb_valid = false; return; }
        int x0 = 1000000, y0 = 1000000, x1 = -1, y1 = -1;
        for (const auto& p : paths)
            for (int c : p) {
                int x = X_div(c), y = Y_div(c);
                if (x < x0) x0 = x; if (x > x1) x1 = x;
                if (y < y0) y0 = y; if (y > y1) y1 = y;
            }
        bb_x0 = x0; bb_y0 = y0; bb_x1 = x1; bb_y1 = y1; bb_valid = (x1 >= x0);
    }
};
struct DiskOffset { int16_t dx, dy, r2; };

static vector<Net> nets;
static unordered_map<int, int> net_id_to_idx;
static unordered_map<string, int> net_name_to_idx;
static vector<RectBox> neck_boxes;
static RectBox global_soft_box;
static bool has_global_soft_box = false;
static vector<DiskOffset> disk_all, disk_r16;
static constexpr int SH_CELL = 32;
static int sh_nx = 1, sh_ny = 1;
static vector<vector<int>> sh_bins;
static vector<uint32_t> sh_seen;
static uint32_t sh_gen = 0;

static bool use_guided = false, mode_tree = false, mode_star = false, mode_corridor = false;
static bool mode_compact = false, mode_daisy = false, mode_multidrop = false, post_converge_soft_fwd = false;
static int pressure = 0, via_cost = 0, bend_cost = 0, spread_cost = 0, global_out_penalty = 8;
static int max_data_vias = 2, max_acc_vias = 4, exact_data_vias = 0, open_r2 = 6;
static int ortho_bias = 0, inner_bonus = 0, min_exact_via_dist2 = 100, astar_layers = 1;
static int current_iter = 0, last_nc = 999;
static long long explored = 0;

static void ensure_astar_layers(int req_layers) {
    if (req_layers <= astar_layers) return;
    astar_layers = req_layers;
    size_t sz = size_t(astar_layers) * size_t(LN);
    a_hot.ensure_zero_grow(sz);
    a_prev_dir.ensure_zero_grow(sz);
    if (a_last_via.len > 0) a_last_via.ensure_zero_grow(sz);
}
static void ensure_last_via_buf() {
    size_t sz = size_t(astar_layers) * size_t(LN);
    if (a_last_via.len < sz) a_last_via.ensure_zero_grow(sz);
}

static void rebuild_disk_for_open_r2() {
    disk_all.clear(); disk_r16.clear();
    int max_r2 = max(25, open_r2 + 4), max_r = int(ceil(sqrt(double(max_r2))));
    for (int dx = -max_r; dx <= max_r; ++dx)
        for (int dy = -max_r; dy <= max_r; ++dy) {
            int r2 = dx * dx + dy * dy;
            if (r2 <= max_r2) {
                disk_all.push_back({int16_t(dx), int16_t(dy), int16_t(r2)});
                if (r2 <= 16) disk_r16.push_back({int16_t(dx), int16_t(dy), int16_t(r2)});
            }
        }
    auto by_r2 = [](const DiskOffset& a, const DiskOffset& b) { return a.r2 < b.r2; };
    sort(disk_all.begin(), disk_all.end(), by_r2);
    sort(disk_r16.begin(), disk_r16.end(), by_r2);
}

static void bake_static_pen_lut() {
    const int out_pen = mode_corridor ? max(20, global_out_penalty * 4) : (mode_compact ? global_out_penalty : 0);
    for (int z = 0; z < NLAYERS; ++z) {
        const bool is_outer = (NLAYERS > 2) && (z == 0 || z == NLAYERS - 1);
        const int zbase = z * N;
        for (int y = 0; y < H; ++y) {
            const int ybase = zbase + y * W;
            for (int x = 0; x < W; ++x) {
                const int qi = ybase + x;
                uint16_t sf = g_cells[qi].spen_flags & BIT_NECK;
                int pen = int(g_void_pen[qi]);
                if (has_global_soft_box && !global_soft_box.contains(x, y)) { sf |= BIT_OUT_SOFT; pen += out_pen; }
                if (inner_bonus > 0 && is_outer && !(sf & BIT_NECK)) pen += inner_bonus;
                g_cells[qi].spen_flags = sf | uint16_t(min(int(SPEN_MASK), pen));
            }
        }
    }
    const int v_out_pen = mode_corridor ? max(20, global_out_penalty * 4) : (mode_compact ? global_out_penalty : 0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int vq = LN + y * W + x;
            uint16_t sf = g_cells[vq].spen_flags & BIT_NECK;
            int pen = 0;
            if (has_global_soft_box && !global_soft_box.contains(x, y)) { sf |= BIT_OUT_SOFT; pen += v_out_pen; }
            if (mode_corridor && !(sf & BIT_NECK)) pen += 95;
            g_cells[vq].spen_flags = sf | uint16_t(min(int(SPEN_MASK), pen));
        }
    }
}

static void init_grid(int w, int h, int margin, int nlayers = 2) {
    W = w; H = h; N = W * H; NLAYERS = nlayers; LN = NLAYERS * N; TOTAL_CELLS = (NLAYERS + 1) * N; MARGIN = margin;
    DIRS[0] = 1; DIRS[1] = 1 + W; DIRS[2] = W; DIRS[3] = W - 1;
    DIRS[4] = -1; DIRS[5] = -1 - W; DIRS[6] = -W; DIRS[7] = 1 - W;
    g_cells.assign_zero(TOTAL_CELLS);
    g_void_pen.assign_zero(TOTAL_CELLS);
    g_in_dirty_hist.assign_zero(TOTAL_CELLS);
    g_dirty_hist.clear(); g_dirty_hist.reserve(8192);
    astar_layers = 1;
    a_hot.assign_zero(LN);
    a_prev_dir.assign_zero(LN);
    g_targets.assign_zero(LN);
    g_target_base_vias.assign_zero(LN);
    g_self_soft_pen.assign_zero(LN);
    pq_init();
    sh_nx = max(1, (W + SH_CELL - 1) / SH_CELL);
    sh_ny = max(1, (H + SH_CELL - 1) / SH_CELL);
    sh_bins.assign(size_t(sh_nx) * size_t(sh_ny), {});
    rebuild_disk_for_open_r2();
    for (int z = 0; z < NLAYERS; ++z) {
        int zb = z * N;
        for (int y = 0; y < H; ++y) {
            bool ye = (y < MARGIN || y >= H - MARGIN);
            int row = zb + y * W;
            for (int x = 0; x < W; ++x)
                if (ye || x < MARGIN || x >= W - MARGIN) block_cell(row + x, -1);
        }
    }
}

static void mark_neck_boxes() {
    for (const auto& nb : neck_boxes) {
        int x0 = max(0, nb.x0), x1 = min(W - 1, nb.x1), y0 = max(0, nb.y0), y1 = min(H - 1, nb.y1);
        for (int y = y0; y <= y1; ++y) {
            int row = y * W;
            for (int x = x0; x <= x1; ++x) {
                int xy = row + x;
                for (int z = 0; z < NLAYERS; ++z) g_cells[xy + z * N].spen_flags |= BIT_NECK;
                g_cells[LN + xy].spen_flags |= BIT_NECK;
            }
        }
    }
}

struct PendingFixed { int layer = 0, owner = -1; double ax = 0, ay = 0, bx = 0, by = 0, r = 0; };
struct PendingVoidRect { int layer = 1, x0 = 0, y0 = 0, x1 = 0, y1 = 0, penalty = 40; };
struct PendingVoidSeg { int layer = 1; double ax = 0, ay = 0, bx = 0, by = 0, r = 0.45; int penalty = 40; };
struct PendingVoidPoly { int layer = 1, penalty = 40; vector<pair<double, double>> pts; };

static inline bool point_in_poly(double px, double py, const vector<pair<double, double>>& pts) {
    bool inside = false;
    for (size_t i = 0, j = pts.size() - 1; i < pts.size(); j = i++) {
        double xi = pts[i].first, yi = pts[i].second, xj = pts[j].first, yj = pts[j].second;
        if (((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-18) + xi)) inside = !inside;
    }
    return inside;
}

static void read_board_file(const string& board_file, int cli_edv, int cli_r2, int cli_mdv, int cli_mav, int cli_ob, int cli_ib) {
    ifstream f(board_file);
    if (!f) throw runtime_error("Cannot open board file: " + board_file);
    bool initialized = false;
    vector<PendingFixed> pf_v; vector<PendingVoidRect> pvr; vector<PendingVoidSeg> pvs; vector<PendingVoidPoly> pvp;
    vector<pair<string, RectBox>> pcor; vector<pair<string, HubPt>> phub;
    string tag;
    while (f >> tag) {
        if (tag == "board") {
            string hl; getline(f, hl); istringstream hdr(hl);
            int w = 0, h = 0, m = 0, nl = 2; hdr >> w >> h >> m; if (!(hdr >> nl)) nl = 2;
            init_grid(w, h, m, nl); initialized = true;
        } else if (tag == "neck") { RectBox nb; f >> nb.x0 >> nb.y0 >> nb.x1 >> nb.y1; neck_boxes.push_back(nb); }
        else if (tag == "softbox") { f >> global_soft_box.x0 >> global_soft_box.y0 >> global_soft_box.x1 >> global_soft_box.y1 >> global_out_penalty; has_global_soft_box = true; }
        else if (tag == "corridor") { string n; RectBox c; f >> n >> c.x0 >> c.y0 >> c.x1 >> c.y1 >> c.layer_pref >> c.penalty; pcor.emplace_back(n, c); }
        else if (tag == "hub") { string n; HubPt h; f >> n >> h.x >> h.y >> h.z; phub.emplace_back(n, h); }
        else if (tag == "fixed") { PendingFixed pf; f >> pf.layer >> pf.owner >> pf.ax >> pf.ay >> pf.bx >> pf.by >> pf.r; pf_v.push_back(pf); }
        else if (tag == "void_rect") { PendingVoidRect vr; f >> vr.layer >> vr.x0 >> vr.y0 >> vr.x1 >> vr.y1 >> vr.penalty; pvr.push_back(vr); }
        else if (tag == "void_seg") { PendingVoidSeg vs; f >> vs.layer >> vs.ax >> vs.ay >> vs.bx >> vs.by >> vs.r >> vs.penalty; pvs.push_back(vs); }
        else if (tag == "void_poly") {
            PendingVoidPoly vp; int cnt = 0; f >> vp.layer >> vp.penalty >> cnt;
            for (int j = 0; j < cnt; ++j) { double px, py; f >> px >> py; vp.pts.emplace_back(px * 10.0, py * 10.0); }
            if (vp.pts.size() >= 3) pvp.push_back(move(vp));
        } else if (tag == "exact_data_vias") f >> exact_data_vias;
        else if (tag == "open_r2") f >> open_r2;
        else if (tag == "ortho_bias") f >> ortho_bias;
        else if (tag == "inner_bonus") f >> inner_bonus;
        else if (tag == "via_caps") f >> max_data_vias >> max_acc_vias;
        else if (tag == "net") {
            Net s; int cnt = 0; f >> s.id >> s.name >> s.is_pair >> s.is_data >> cnt;
            for (int j = 0; j < cnt; ++j) {
                int x, y, z; f >> x >> y >> z;
                s.pins.push_back(idx(clamp(x, MARGIN, W - MARGIN - 1), clamp(y, MARGIN, H - MARGIN - 1), clamp(z, 0, NLAYERS - 1)));
            }
            int pos = int(nets.size()); net_id_to_idx[s.id] = pos; net_name_to_idx[s.name] = pos; nets.push_back(move(s));
        } else { string rest; getline(f, rest); }
    }
    if (!initialized) throw runtime_error("Missing board header");
    if (cli_edv >= 0) exact_data_vias = cli_edv;
    if (cli_r2 >= 0) open_r2 = cli_r2;
    if (cli_mdv >= 0) max_data_vias = cli_mdv;
    if (cli_mav >= 0) max_acc_vias = cli_mav;
    if (cli_ob >= 0) ortho_bias = cli_ob;
    if (cli_ib >= 0) inner_bonus = cli_ib;
    rebuild_disk_for_open_r2();
    mark_neck_boxes();

    for (const auto& vr : pvr) {
        const bool all_sig = (vr.layer == -1) || (NLAYERS == 2 && vr.layer == 2);
        uint16_t pen = uint16_t(min(int(SPEN_MASK), vr.penalty));
        for (int y = max(0, vr.y0); y <= min(H - 1, vr.y1); ++y)
            for (int x = max(0, vr.x0); x <= min(W - 1, vr.x1); ++x)
                for (int z = 0; z < NLAYERS; ++z)
                    if (all_sig || vr.layer == z) { int qi = y * W + x + z * N; if (pen > g_void_pen[qi]) g_void_pen[qi] = pen; }
    }
    for (const auto& vs : pvs) {
        const bool all_sig = (vs.layer == -1) || (NLAYERS == 2 && vs.layer == 2);
        double ax = vs.ax * 10, ay = vs.ay * 10, bx = vs.bx * 10, by = vs.by * 10, r = vs.r * 10, r2 = r * r;
        double dx = bx - ax, dy = by - ay, il2 = 1.0 / (dx * dx + dy * dy + 1e-9);
        uint16_t pen = uint16_t(min(int(SPEN_MASK), vs.penalty));
        for (int y = max(0, int(floor(min(ay, by) - r))); y <= min(H - 1, int(ceil(max(ay, by) + r))); ++y)
            for (int x = max(0, int(floor(min(ax, bx) - r))); x <= min(W - 1, int(ceil(max(ax, bx) + r))); ++x) {
                double t = clamp(((x - ax) * dx + (y - ay) * dy) * il2, 0.0, 1.0);
                double ex = x - ax - t * dx, ey = y - ay - t * dy;
                if (ex * ex + ey * ey <= r2)
                    for (int z = 0; z < NLAYERS; ++z)
                        if (all_sig || vs.layer == z) { int qi = y * W + x + z * N; if (pen > g_void_pen[qi]) g_void_pen[qi] = pen; }
            }
    }
    for (const auto& vp : pvp) {
        const bool all_sig = (vp.layer == -1) || (NLAYERS == 2 && vp.layer == 2);
        double minx = 1e9, miny = 1e9, maxx = -1e9, maxy = -1e9;
        for (const auto& [px, py] : vp.pts) { minx = min(minx, px); maxx = max(maxx, px); miny = min(miny, py); maxy = max(maxy, py); }
        uint16_t pen = uint16_t(min(int(SPEN_MASK), vp.penalty));
        for (int y = max(0, int(floor(miny))); y <= min(H - 1, int(ceil(maxy))); ++y)
            for (int x = max(0, int(floor(minx))); x <= min(W - 1, int(ceil(maxx))); ++x)
                if (point_in_poly(double(x), double(y), vp.pts))
                    for (int z = 0; z < NLAYERS; ++z)
                        if (all_sig || vp.layer == z) { int qi = y * W + x + z * N; if (pen > g_void_pen[qi]) g_void_pen[qi] = pen; }
    }
    bake_static_pen_lut();

    for (const auto& pf : pf_v) {
        const bool all_l = (pf.layer == -1) || (NLAYERS == 2 && pf.layer == 2);
        const bool via_o = (pf.layer == -2) || (NLAYERS == 2 && pf.layer == 3);
        double ax = pf.ax * 10, ay = pf.ay * 10, bx = pf.bx * 10, by = pf.by * 10, r = pf.r * 10;
        double dx = bx - ax, dy = by - ay, il2 = 1.0 / (dx * dx + dy * dy + 1e-9);
        double vt = r + (all_l ? 3.02 : 3.04), vt2 = vt * vt;
        double gnk = r + 0.44 + (all_l ? 1.00 : 0.90) - 1e-6;
        double gnr = r + 0.70 + (all_l ? 1.00 : 0.90) - 1e-6, gmax2 = gnr * gnr;
        for (int y = max(0, int(floor(min(ay, by) - r - 5))); y <= min(H - 1, int(ceil(max(ay, by) + r + 5))); ++y)
            for (int x = max(0, int(floor(min(ax, bx) - r - 5))); x <= min(W - 1, int(ceil(max(ax, bx) + r + 5))); ++x) {
                double t = clamp(((x - ax) * dx + (y - ay) * dy) * il2, 0.0, 1.0);
                double ex = x - ax - t * dx, ey = y - ay - t * dy, d2 = ex * ex + ey * ey;
                if (d2 >= vt2 && d2 >= gmax2) continue;
                int xy = y * W + x;
                if (d2 < vt2) block_cell(LN + xy, -1);
                if (via_o) continue;
                double lim = (g_cells[xy].spen_flags & BIT_NECK) ? gnk : gnr;
                if (d2 < lim * lim) {
                    if (all_l) for (int z = 0; z < NLAYERS; ++z) block_cell(xy + z * N, pf.owner);
                    else if (pf.layer >= 0 && pf.layer < NLAYERS) block_cell(xy + pf.layer * N, pf.owner);
                }
            }
    }
    for (const auto& [nn, cb] : pcor) { auto it = net_name_to_idx.find(nn); if (it != net_name_to_idx.end()) { nets[it->second].corridors.push_back(cb); nets[it->second].has_corridor = true; } }
    for (const auto& [nn, hp] : phub) { auto it = net_name_to_idx.find(nn); if (it != net_name_to_idx.end()) nets[it->second].hubs.push_back(hp); }
    sh_seen.assign(nets.size(), 0u);
}

static void stamp_path(const Path& path, int sign) {
    const auto t0 = g_profile ? SteadyClock::now() : SteadyClock::time_point{};
    if (g_profile) ++g_prof.stamp_calls;
    const int open_tr = max(4, open_r2);
    const int via_bo = (open_r2 > 6) ? max(16, open_r2 + 2) : (mode_corridor ? 14 : 12);
    const int hole_o = mode_corridor ? 14 : 12;
    const DiskOffset* dptr = disk_all.data();
    const size_t dsz = disk_all.size();
    CellHot* __restrict cp = g_cells.ptr;
    for (size_t j = 0; j < path.size(); ++j) {
        int i = path[j], bz = i / N, xy = i - bz * N, by = xy / W, bx = xy - by * W;
        bool hole = j > 0 && is_jump(path[j - 1], i);
        bool i_nk = (cp[i].spen_flags & BIT_NECK) != 0;
        int soft_r = i_nk ? 8 : max(19, open_r2 + 9);
        int max_need = hole ? 25 : max(soft_r, max(open_tr, via_bo));
        int zb = bz * N;
        for (size_t di = 0; di < dsz; ++di) {
            int r = dptr[di].r2;
            if (r >= max_need) break;
            int qx = bx + dptr[di].dx, qy = by + dptr[di].dy;
            if (unsigned(qx) >= unsigned(W) || unsigned(qy) >= unsigned(H)) continue;
            int qxy = qy * W + qx, q = zb + qxy;
            CellHot& qc = cp[q];
            bool enk = i_nk || ((qc.spen_flags & BIT_NECK) != 0);
            if (r < (enk ? 4 : open_tr)) qc.busy = uint8_t(int(qc.busy) + sign);
            if (r < soft_r) qc.soft = uint8_t(int(qc.soft) + sign);
            if (r < (enk ? 12 : via_bo)) cp[LN + qxy].busy = uint8_t(int(cp[LN + qxy].busy) + sign);
            if (hole) {
                if (r < (enk ? 12 : hole_o))
                    for (int z = 0; z < NLAYERS; ++z) cp[qxy + z * N].busy = uint8_t(int(cp[qxy + z * N].busy) + sign);
                if (r < 25) cp[LN + qxy].busy = uint8_t(int(cp[LN + qxy].busy) + sign);
            }
        }
    }
    if (g_profile) g_prof.t_stamp_ms += ms_since(t0);
}
static void stamp_net(const Net& s, int sign) { for (const auto& p : s.paths) stamp_path(p, sign); }

static inline bool net_requires_exact_vias(const Net& s) {
    if (exact_data_vias <= 0 || s.locked || !s.data() || s.pins.size() != 2) return false;
    return (layer_of(s.pins[0]) != layer_of(s.pins[1])) == ((exact_data_vias & 1) != 0);
}
static inline int count_path_vias(const Path& p) { int nh = 0; for (size_t j = 1; j < p.size(); ++j) if (is_jump(p[j - 1], p[j])) ++nh; return nh; }

struct FlatViaBFS {
    vector<int32_t> cells_list, head, edge_to, edge_next, dist, max_v, dq;
    vector<uint8_t> edge_w;
    AlignedBuf<int32_t> cid_to_local;
    AlignedBuf<uint32_t> cid_gen;
    uint32_t gen = 0;
    int get_or_add(int cid) {
        if (cid_gen[cid] == gen) return cid_to_local[cid];
        int loc = int(cells_list.size()); cid_gen[cid] = gen; cid_to_local[cid] = loc;
        cells_list.push_back(cid); head.push_back(-1); return loc;
    }
    void add_edge(int u, int v, uint8_t w) {
        int e = int(edge_to.size()); edge_to.push_back(v); edge_w.push_back(w); edge_next.push_back(head[u]); head[u] = e;
    }
    void compute(const vector<Path>& paths, const vector<int>& sink_pins) {
        if (cid_gen.len < size_t(LN)) { cid_gen.assign_zero(LN); cid_to_local.assign_zero(LN); }
        ++gen; cells_list.clear(); head.clear(); edge_to.clear(); edge_next.clear(); edge_w.clear();
        for (const auto& p : paths) {
            int pu = -1, pc = -1;
            for (int c : p) {
                int u = get_or_add(c);
                if (pu >= 0) { uint8_t w = uint8_t(is_jump(pc, c) ? 1 : 0); add_edge(pu, u, w); add_edge(u, pu, w); }
                pu = u; pc = c;
            }
        }
        size_t nv = cells_list.size(); max_v.assign(nv, 0); dist.resize(nv); dq.resize(nv * 2 + 16);
        int mid = int(nv) + 4;
        for (int sink : sink_pins) {
            if (cid_gen[sink] != gen) continue;
            int sl = cid_to_local[sink]; fill(dist.begin(), dist.end(), INF_COST); dist[sl] = 0;
            int ql = mid, qr = mid; dq[qr++] = sl;
            while (ql < qr) {
                int u = dq[ql++], du = dist[u];
                for (int e = head[u]; e >= 0; e = edge_next[e]) {
                    int v = edge_to[e], w = edge_w[e], nd = du + w;
                    if (nd < dist[v]) { dist[v] = nd; if (w == 0) dq[--ql] = v; else dq[qr++] = v; }
                }
            }
            for (size_t u = 0; u < nv; ++u) if (dist[u] < INF_COST && dist[u] > max_v[u]) max_v[u] = dist[u];
        }
    }
    int lookup_max_v(int cid) const { return (cid_gen[cid] != gen) ? 0 : max_v[cid_to_local[cid]]; }
};
static FlatViaBFS g_via_bfs;

static int compute_net_max_path_vias(const Net& s, bool include_passive_tail = true) {
    if (s.paths.empty() || s.pins.size() < 2) return 0;
    vector<int> sinks; size_t end_idx = (!include_passive_tail && s.pins.size() >= 4) ? (s.pins.size() - 1) : s.pins.size();
    for (size_t j = 1; j < end_idx; ++j) sinks.push_back(s.pins[j]);
    g_via_bfs.compute(s.paths, sinks);
    return g_via_bfs.lookup_max_v(s.pins[0]);
}
static inline int dist2_2d(int a, int b) { int dx = X_div(a) - X_div(b), dy = Y_div(a) - Y_div(b); return dx * dx + dy * dy; }

static Path connect_nodes(const Net& net, const Path& roots, int goal, bool strict,
                          int exact_jumps = -1, int max_jumps = -1,
                          const vector<int>* root_init_jumps = nullptr,
                          int min_via_dist2 = 0, int soft_jump_cap = -1,
                          int soft_jump_pen = 0, int max_exp = -1, bool use_self_soft = false) {
    const auto t0 = g_profile ? SteadyClock::now() : SteadyClock::time_point{};
    if (g_profile) ++g_prof.astar_calls;

    ++astar_search_seq;
    const uint32_t open_id = astar_search_seq * 2u;
    const uint32_t done_id = open_id + 1u;
    ++target_search_id;
    const int ln = LN;

    int req_layers = 1;
    if (exact_jumps >= 0) req_layers = max(req_layers, exact_jumps + 1);
    if (max_jumps >= 0) req_layers = max(req_layers, max_jumps + 1);
    if (root_init_jumps != nullptr) for (int rj : *root_init_jumps) req_layers = max(req_layers, rj + 1);
    if (req_layers > 1) ensure_astar_layers(req_layers);
    const bool track_lv = (min_via_dist2 > 0);
    if (track_lv) ensure_last_via_buf();

    const bool use_j = (exact_jumps >= 0 || max_jumps >= 0 || root_init_jumps != nullptr);
    const bool goal_is_ctrl = (!net.pins.empty() && goal == net.pins[0]);
    const bool can_inv_cap = (exact_jumps < 0 && max_jumps >= 0 && root_init_jumps != nullptr &&
                              (mode_corridor || mode_compact) && !mode_tree && !mode_star && goal_is_ctrl);
    const bool invert = can_inv_cap || (!use_j && (mode_corridor || mode_compact) && !mode_tree && !mode_star && goal_is_ctrl);

    int orig_max_j = max_jumps;
    if (can_inv_cap) {
        int min_bv = INF_COST;
        for (size_t ri = 0; ri < roots.size(); ++ri) {
            int bv = (root_init_jumps && ri < root_init_jumps->size()) ? (*root_init_jumps)[ri] : 0;
            if (bv < min_bv) min_bv = bv;
        }
        if (min_bv < INF_COST) max_jumps = max(0, orig_max_j - min_bv);
    }

    const int focus = invert ? roots.front() : goal;
    const int fx = X_div(focus), fy = Y_div(focus), goal_z = goal / N, net_id = net.id;
    if (invert) {
        for (size_t ri = 0; ri < roots.size(); ++ri) {
            g_targets[roots[ri]] = target_search_id;
            g_target_base_vias[roots[ri]] = uint16_t((root_init_jumps && ri < root_init_jumps->size()) ? (*root_init_jumps)[ri] : 0);
        }
    } else {
        g_targets[goal] = target_search_id;
        g_target_base_vias[goal] = 0;
    }

    int low = MAXC, high = 0;
    pq_reset();
    const bool h_strict = strict, h_corr = mode_corridor, h_compact = mode_compact;
    const int lp = pressure, ls = spread_cost, lb = bend_cost, lvc = via_cost;
    const int lo = ortho_bias, lod = ortho_bias / 3, lm = MARGIN;
    const int mx_x = W - lm, mx_y = H - lm, w = W, np = N, nl = NLAYERS;
    const int b90 = strict ? 650 : 85;
    const CellHot* __restrict cp = g_cells.ptr;
    AStarHot* __restrict hp = a_hot.ptr;
    uint32_t* __restrict pdp = a_prev_dir.ptr;
    int32_t* __restrict lvp = track_lv ? a_last_via.ptr : nullptr;
    const uint32_t* __restrict ssp = g_self_soft_pen.ptr;
    const int h_shift_div = h_corr ? 3 : 5;
    (void)h_shift_div;

    auto push = [&](int cell, int cx, int cy, int cz, int j, int g, int prev_st, int dir, int lv) {
        const int st = cell + j * ln;
        AStarHot& nd = hp[st];
        if (nd.gen >= open_id && nd.dist <= g) return;
        nd.gen = open_id;
        nd.dist = g;
        pdp[st] = pack_prev_dir(prev_st, dir);
        if (track_lv) lvp[st] = lv;
        const int rem_j = (exact_jumps >= 0 && j < exact_jumps) ? (exact_jumps - j) : 0;
        const int est = octile_xy(cx, cy, fx, fy) + (!invert && rem_j == 0 && cz != goal_z ? lvc : 0);
        const int h_tot = est + rem_j * lvc + (h_strict ? 0 : (h_corr ? est / 3 : est / 5));
        int key = g + h_tot;
        if (key >= MAXC) key = MAXC - 1;
        else if (key < 0) key = 0;
        pq_push(key, st, g, low, high);
    };

    if (invert) {
        push(goal, X_div(goal), Y_div(goal), goal_z, 0, 0, -1, 8, -1);
    } else {
        for (size_t ri = 0; ri < roots.size(); ++ri) {
            int j0 = (root_init_jumps && ri < root_init_jumps->size()) ? (*root_init_jumps)[ri] : 0;
            if ((max_jumps >= 0 && j0 > max_jumps) || (exact_jumps >= 0 && j0 > exact_jumps)) continue;
            int rc = roots[ri], rz = rc / np, rxy = rc - rz * np, ry = rxy / w, rx = rxy - ry * w;
            push(rc, rx, ry, rz, j0, 0, -1, 8, -1);
        }
    }

    int local_exp = 0;
    while (low <= high) {
        int32_t head = g_bucket_head[low];
        if (head < 0) { ++low; continue; }
        const PQNode pqn = g_pq_arena[head];
        g_bucket_head[low] = pqn.next;
        const int st = pqn.st, g = pqn.g;
        const AStarHot a = hp[st];
        if (a.dist != g || a.gen == done_id) continue;

        // Division-free j / i decode (at most 4 subtractions!)
        int cur_j = 0, i = st;
        if (use_j) {
            while (i >= ln) { i -= ln; ++cur_j; }
        }
        if (g_targets[i] == target_search_id &&
            (exact_jumps < 0 || cur_j == exact_jumps) &&
            (!can_inv_cap || (cur_j + int(g_target_base_vias[i]) <= orig_max_j))) {
            Path ans; int cur = st;
            while (cur >= 0) {
                int ci = cur; if (use_j) { while (ci >= ln) ci -= ln; }
                ans.push_back(ci); cur = unpack_prev(pdp[cur]);
            }
            if (!invert) reverse(ans.begin(), ans.end());
            if (g_profile) g_prof.t_astar_ms += ms_since(t0);
            return ans;
        }
        hp[st].gen = done_id;
        ++explored;
        if (g_profile) ++g_prof.total_exp;
        if (max_exp > 0 && ++local_exp > max_exp) { if (g_profile) g_prof.t_astar_ms += ms_since(t0); return {}; }

        int iz = 0, xy = i;
        while (xy >= np) { xy -= np; ++iz; }
        const int iy = xy / w, ix = xy - iy * w;
        const int adir = unpack_dir(pdp[st]);
        const int alv = track_lv ? lvp[st] : -1;
        const int j_base = cur_j * ln;
        const bool iz_even = (iz & 1) == 0;

        for (int d = 0; d < 8; ++d) {
            const int nx = ix + DX8[d], ny = iy + DY8[d];
            if (nx < lm || nx >= mx_x || ny < lm || ny >= mx_y) continue;
            const int q = i + DIRS[d];
            const int qst = use_j ? (q + j_base) : q;
            if (hp[qst].gen == done_id) continue;
            // SINGLE 8-byte load brings owner + busy + soft + hist + static_pen + neck + out_soft!
            const CellHot c = cp[q];
            if ((c.owner && c.owner != net_id) || (c.busy && h_strict)) continue;
            int cost = STEP_COST8[d] + int(c.spen_flags & SPEN_MASK);
            if (lo > 0) {
                if (d & 1) cost += lod;
                else if (iz_even ? (d == 2 || d == 6) : (d == 0 || d == 4)) cost += lo;
            }
            if (use_self_soft && ssp[q] == self_soft_id) cost += 260;
            if (adir != 8 && d != adir) {
                int dif = abs(adir - d);
                if (dif > 2 && dif < 6) cost += 400;
                cost += lb + ((dif == 2 || dif == 6) ? b90 : 0);
            }
            if (c.soft) {
                if (!(c.spen_flags & BIT_NECK)) cost += ls + (h_corr ? 2 : 0);
                if (h_compact && h_strict) cost += min(40, 2 * int(c.soft));
            }
            if (c.busy) cost += lp;
            if (!h_strict) cost += int(c.hist);
            push(q, nx, ny, iz, cur_j, g + cost, st, d, alv);
        }

        int next_j = cur_j, next_lv = alv; bool can_drill = true;
        if (use_j) {
            next_j = cur_j + 1;
            if ((exact_jumps >= 0 && next_j > exact_jumps) || (max_jumps >= 0 && next_j > max_jumps)) can_drill = false;
            if (can_drill && track_lv && alv >= 0) {
                int vdy = iy - (alv / w), vdx = ix - (alv % w);
                if (vdx * vdx + vdy * vdy < min_via_dist2) can_drill = false;
            }
            next_lv = xy;
        }
        if (can_drill) {
            const CellHot vc = cp[LN + xy];
            if ((!vc.owner || vc.owner == net_id) && !(vc.busy && h_strict)) {
                int dc = lvc + int(vc.spen_flags & SPEN_MASK);
                if (soft_jump_cap >= 0 && next_j > soft_jump_cap) dc += soft_jump_pen;
                if (vc.busy) dc += lp * 5;
                if (!h_strict) dc += int(vc.hist);
                const int njb = next_j * ln;
                for (int nz = 0; nz < nl; ++nz) {
                    if (nz == iz) continue;
                    const int q = xy + nz * np, qst = use_j ? (q + njb) : q;
                    if (hp[qst].gen == done_id) continue;
                    const CellHot qc = cp[q];
                    if ((qc.owner && qc.owner != net_id) || (qc.busy && h_strict)) continue;
                    push(q, ix, iy, nz, next_j, g + dc, st, 8, next_lv);
                }
            }
        }
    }
    if (g_profile) g_prof.t_astar_ms += ms_since(t0);
    return {};
}

static bool reroute_net(Net& s, bool strict) {
    if (s.locked) return true;
    auto old = s.paths; stamp_net(s, -1); s.paths.clear();
    auto route_span = [&](const Path& roots, int goal, int span_cap, int soft_cap, int soft_pen, const FlatViaBFS* vbfs, bool self_s = false) -> Path {
        int fast_exp = post_converge_soft_fwd ? 35000 : -1;
        Path p = connect_nodes(s, roots, goal, strict, -1, -1, nullptr, 0, -1, 0, fast_exp, self_s);
        if (!p.empty()) {
            int pv = count_path_vias(p), bv = 0;
            if (vbfs) bv = vbfs->lookup_max_v((p.front() == goal) ? p.back() : p.front());
            if (bv + pv <= span_cap || (!strict && current_iter < 10)) return p;
        }
        vector<int> ij; const vector<int>* ijp = nullptr; int eff_cap = span_cap;
        if (vbfs) {
            ij.reserve(roots.size()); int mjr = INF_COST;
            for (int r : roots) { int rj = vbfs->lookup_max_v(r); ij.push_back(rj); if (rj < mjr) mjr = rj; }
            ijp = &ij; eff_cap = max(mjr == INF_COST ? 0 : mjr, span_cap);
        }
        int cap_exp = post_converge_soft_fwd ? 45000 : (exact_data_vias > 0 ? (strict ? -1 : 180000) : (NLAYERS > 2 ? (strict ? 85000 : 40000) : (strict ? 110000 : 90000)));
        Path pc = connect_nodes(s, roots, goal, strict, -1, eff_cap, ijp, 0, soft_cap, soft_pen, cap_exp, self_s);
        return (!pc.empty()) ? pc : (!strict ? p : Path{});
    };
    bool ok = true;
    if (s.pins.size() == 2) {
        Path p;
        if (net_requires_exact_vias(s)) {
            p = connect_nodes(s, Path{s.pins[0]}, s.pins[1], strict, exact_data_vias, exact_data_vias, nullptr, min_exact_via_dist2);
            if (!p.empty()) reverse(p.begin(), p.end());
        } else p = connect_nodes(s, Path{s.pins[1]}, s.pins[0], strict);
        if (p.empty()) ok = false; else s.paths.push_back(move(p));
    } else {
        int lp = int(s.pins.size()) - 1;
        vector<int> ds; size_t se = (s.pins.size() >= 4) ? (s.pins.size() - 1) : s.pins.size();
        for (size_t j = 1; j < se; ++j) ds.push_back(s.pins[j]);
        for (int j = lp - 1; j >= 0; --j) {
            Path roots{s.pins[j + 1]};
            if (!mode_daisy && !s.paths.empty()) {
                const auto& bef = s.paths.back(); int d = 0;
                for (int k = int(bef.size()) - 2; k >= 0; --k) {
                    d += octile(bef[k], bef[k + 1]);
                    if (!(mode_multidrop && j == 0) && (d > 160 || dist2_2d(bef[k], s.pins[j + 1]) > 256)) break;
                    if (int(roots.size()) >= 64) break;
                    roots.push_back(bef[k]);
                }
            }
            Path path; bool is_tail = (s.pins.size() >= 4 && j == lp - 1);
            if (j == 0 && !s.paths.empty()) {
                g_via_bfs.compute(s.paths, ds);
                path = route_span(roots, s.pins[j], max_acc_vias, max(2, max_acc_vias - 1), 500, &g_via_bfs, false);
            } else {
                int sc = min(2, max_acc_vias);
                path = route_span(roots, s.pins[j], sc, is_tail ? 1 : 2, is_tail ? 600 : 1400, nullptr);
                if (path.empty() && sc < max_acc_vias) path = route_span(roots, s.pins[j], max_acc_vias, 2, 1400, nullptr);
            }
            if (path.empty()) { ok = false; break; }
            s.paths.push_back(move(path));
        }
    }
    if (!ok) s.paths = move(old);
    s.refresh_bbox(); stamp_net(s, 1); return ok;
}

static int net_conflicts(Net& s, bool learn) {
    const auto t0 = g_profile ? SteadyClock::now() : SteadyClock::time_point{};
    stamp_net(s, -1); int n = 0;
    const DiskOffset* dptr = disk_r16.data(); const size_t dsz = disk_r16.size();
    for (const auto& p : s.paths) {
        for (size_t k = 0; k < p.size(); ++k) {
            int i = p[k];
            auto pen = [&](int q, int scale) {
                if (!g_cells[q].busy) return;
                ++n; if (!learn) return;
                int bz = q / N, xy = q - bz * N, by = xy / W, bx = xy - by * W; bool is_sig = q < LN;
                for (size_t di = 0; di < dsz; ++di) {
                    int qx = bx + dptr[di].dx, qy = by + dptr[di].dy;
                    if (unsigned(qx) >= unsigned(W) || unsigned(qy) >= unsigned(H)) continue;
                    int r2 = dptr[di].r2, qxy = qy * W + qx;
                    if (is_sig) { add_hist(bz * N + qxy, scale * (r2 == 0 ? 34 : (r2 <= 2 ? 12 : 3))); add_hist(LN + qxy, 20); }
                    else add_hist(LN + qxy, 20 * scale);
                }
            };
            pen(i, 1); if (k > 0 && is_jump(i, p[k - 1])) pen(via_idx(i), 5);
        }
    }
    stamp_net(s, 1);
    if (g_profile) g_prof.t_conflict_ms += ms_since(t0);
    return n;
}

static void decay_hist_sparse(int num, int den) {
    size_t out = 0;
    for (size_t i = 0; i < g_dirty_hist.size(); ++i) {
        int32_t c = g_dirty_hist[i];
        uint16_t nh = uint16_t((int(g_cells[c].hist) * num) / den);
        g_cells[c].hist = nh;
        if (nh > 0) g_dirty_hist[out++] = c; else g_in_dirty_hist[c] = 0;
    }
    if (g_profile) g_prof.hist_decay_ops += long long(g_dirty_hist.size());
    g_dirty_hist.resize(out);
}
static void append_int(string& buf, int v) {
    char tmp[16], *p = tmp + 16; if (v == 0) { buf.push_back('0'); return; }
    unsigned u = unsigned(v); while (u > 0) { *--p = char('0' + (u % 10u)); u /= 10u; } buf.append(p, tmp + 16 - p);
}
static void save_routes(const string& out_file) {
    const auto t0 = g_profile ? SteadyClock::now() : SteadyClock::time_point{};
    string buf; buf.reserve(65536); int ep[32];
    for (const auto& s : nets) {
        int nep = 0;
        for (const auto& p : s.paths) if (p.size() >= 2 && nep + 2 <= 32) { ep[nep++] = p.front(); ep[nep++] = p.back(); }
        auto is_ep = [&](int c) { for (int e = 0; e < nep; ++e) if (ep[e] == c) return true; return false; };
        for (const auto& p : s.paths) {
            if (p.size() < 2) continue;
            buf.append(s.name);
            for (size_t j = 0; j < p.size(); ++j) {
                if (j > 0 && j + 1 < p.size() && !is_ep(p[j]) && !is_jump(p[j - 1], p[j]) && !is_jump(p[j], p[j + 1]) && (p[j] - p[j - 1]) == (p[j + 1] - p[j])) continue;
                int z = p[j] / N, xy = p[j] - z * N, y = xy / W, x = xy - y * W;
                buf.push_back(' '); append_int(buf, x); buf.push_back(' '); append_int(buf, y); buf.push_back(' '); append_int(buf, z);
            }
            buf.push_back('\n');
        }
    }
    ofstream f(out_file, ios::binary); f.write(buf.data(), streamsize(buf.size()));
    if (g_profile) { g_prof.t_save_ms += ms_since(t0); ++g_prof.save_writes; }
}
static double get_peak_rss_mb() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return double(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
#endif
    return 0.0;
}
static string get_arg(int argc, char** argv, const string& flag, const string& def = "") {
    for (int i = 1; i + 1 < argc; ++i) if (string(argv[i]) == flag) return argv[i + 1];
    return def;
}
static bool has_flag(int argc, char** argv, const string& flag) {
    for (int i = 1; i < argc; ++i) if (string(argv[i]) == flag) return true;
    return false;
}

int main(int argc, char** argv) {
    try {
        const auto t_total0 = SteadyClock::now();
        string board_file = get_arg(argc, argv, "--board"), out_file = get_arg(argc, argv, "--out");
        if (board_file.empty() || out_file.empty()) return 2;
        int seed = stoi(get_arg(argc, argv, "--seed", "1"));
        int target_via = stoi(get_arg(argc, argv, "--via-cost", "420"));
        int sep = stoi(get_arg(argc, argv, "--spread", "6"));
        int max_iters = stoi(get_arg(argc, argv, "--iters", "160"));
        int cli_edv = stoi(get_arg(argc, argv, "--exact-data-vias", "-1"));
        int cli_r2 = stoi(get_arg(argc, argv, "--open-r2", "-1"));
        int cli_mdv = stoi(get_arg(argc, argv, "--max-data-vias", "-1"));
        int cli_mav = stoi(get_arg(argc, argv, "--max-acc-vias", "-1"));
        int cli_ob = stoi(get_arg(argc, argv, "--ortho-bias", "-1"));
        int cli_ib = stoi(get_arg(argc, argv, "--inner-bonus", "-1"));
        string mode = get_arg(argc, argv, "--mode", "fly_by"), style = get_arg(argc, argv, "--style", "compact");
        g_profile = has_flag(argc, argv, "--profile");
        g_save_every_iter = has_flag(argc, argv, "--save-every-iter");
        mode_tree = (mode == "t_topology"); mode_multidrop = (mode == "multidrop");
        mode_star = (mode == "star"); mode_daisy = (mode == "daisy_chain");
        mode_corridor = (style == "corridor"); mode_compact = (style == "compact");

        const auto t_i0 = SteadyClock::now();
        read_board_file(board_file, cli_edv, cli_r2, cli_mdv, cli_mav, cli_ob, cli_ib);
        g_prof.t_init_ms = ms_since(t_i0);

        mt19937 rng(seed); vector<int> order(nets.size()); iota(order.begin(), order.end(), 0);
        int clean = 0, clean_zc = 0, best_total = INF_COST; bool routed_ok = false;
        for (int iter = 0; iter < max_iters; ++iter) {
            current_iter = iter; explored = 0; bool strict = clean > 0;
            pressure = min(2000, 14 + iter * 6 + max(0, iter - 20) * 36);
            if (mode_corridor && iter % 4 == 3 && !strict) decay_hist_sparse(7, 8);
            if (mode_compact && !strict && iter % 9 == 8) decay_hist_sparse(3, 4);
            if (iter > 40 && iter % 25 == 0 && !strict) { decay_hist_sparse(2, 3); pressure = mode_corridor ? max(290, pressure / 2) : max(240, pressure / 2); }
            via_cost = strict ? max(840, target_via * 2) : target_via;
            if (mode_compact && !strict && exact_data_vias <= 0) via_cost = (iter > 18 ? target_via : max(120, target_via / 2));
            spread_cost = strict ? sep : min(3, sep); bend_cost = strict ? 68 : 22;
            shuffle(order.begin(), order.end(), rng);
            for (int k : order) {
                Net& s = nets[k]; if (s.locked) continue;
                if (!strict && iter > 8 && (iter % 8) && (iter % 25) && !s.paths.empty() && net_conflicts(s, false) == 0) continue;
                reroute_net(s, strict);
            }
            int nc = 0, total = 0, holes = 0, missing = 0, bad_dv = 0, max_apv = 0;
            for (auto& s : nets) {
                if (s.paths.empty()) { ++missing; ++nc; continue; }
                int c = s.locked ? 0 : net_conflicts(s, true); if (c > 0) ++nc; total += c;
                int nh = 0; for (const auto& p : s.paths) for (size_t j = 1; j < p.size(); ++j) nh += is_jump(p[j], p[j - 1]);
                holes += nh; if (net_requires_exact_vias(s) && nh != exact_data_vias) ++bad_dv;
                if (!s.locked && !s.data() && s.pins.size() >= 3) max_apv = max(max_apv, compute_net_max_path_vias(s, false));
            }
            cerr << "iter " << iter << " nets=" << nc << " missing=" << missing << " conflict=" << total
                 << " vias=" << holes << " bad_dv=" << bad_dv << " max_acc_pv=" << max_apv << " expansions=" << explored << endl;
            if (!nc && !missing && !bad_dv) ++clean_zc; else clean_zc = 0;
            if (g_save_every_iter || total < best_total || iter == max_iters - 1) { if (total < best_total) best_total = total; save_routes(out_file); }
            if (!nc && !missing && !bad_dv && ++clean >= 6) { routed_ok = true; break; }
        }
        if (g_profile) {
            double tot_ms = ms_since(t_total0);
            double grid_mb = double(g_cells.bytes() + g_void_pen.bytes()) / (1024.0 * 1024.0);
            double astar_mb = double(a_hot.bytes() + a_prev_dir.bytes() + a_last_via.bytes()) / (1024.0 * 1024.0);
            double mexp = (g_prof.t_astar_ms > 0) ? (double(g_prof.total_exp) / 1e6) / (g_prof.t_astar_ms / 1000.0) : 0.0;
            double mexp_w = (tot_ms > 0) ? (double(g_prof.total_exp) / 1e6) / (tot_ms / 1000.0) : 0.0;
            cerr << "PROFILE total_ms=" << tot_ms << " init_ms=" << g_prof.t_init_ms << " astar_ms=" << g_prof.t_astar_ms
                 << " stamp_ms=" << g_prof.t_stamp_ms << " conflict_ms=" << g_prof.t_conflict_ms
                 << " save_ms=" << g_prof.t_save_ms << " save_writes=" << g_prof.save_writes
                 << " astar_calls=" << g_prof.astar_calls << " total_exp=" << g_prof.total_exp
                 << " astar_Mexp_s=" << mexp << " wall_Mexp_s=" << mexp_w
                 << " grid_MB=" << grid_mb << " astar_MB=" << astar_mb << " peak_rss_MB=" << get_peak_rss_mb()
                 << " hist_decay_ops=" << g_prof.hist_decay_ops << endl;
        }
        return routed_ok ? 0 : 1;
    } catch (const exception& e) { cerr << "ERROR: " << e.what() << endl; return 3; }
}
