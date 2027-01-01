// Generalized negotiated 0.10 mm octilinear corridor & atomic neighborhood
// rip-up router on 2 to 6 signal layers.
//
// Assimilated and generalized from baseline_codex/route.cpp (read-only ref):
//   - Dynamic board dimensions (W, H) and margin (supports 72x64 mm Zynq-7020,
//     108x80 mm Kintex-7 XC7K325T + 4x inline DDR3L, and arbitrary future boards)
//   - Dynamic BGA neckdown boxes (U1 + U2..UN)
//   - Arbitrary pre-locked routes (e.g. coupled 0.120/0.180 mm CK + DQS0..7 rails)
//   - Soft per-net/global corridor boxes & optional Steiner hub waypoints (M0/M_L/M_R/H)
//   - Bounds-safe disk stamping (zero row wraparound)
//   - Strict via-count caps (<=2 on DQ/DM/DQS, <=4 on ACC/RST) and obtuse-bend bias
//   - O(1) Dial-bucket A* + atomic 2-6 net neighborhood rip-up refine()
//
// All integer grid coordinates are in 0.10 mm units (10 units == 1.00 mm).

#include "xp_simd.hpp"
#include "row_bus.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <future>
#include <memory>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

static constexpr int INF_COST = 100000000;
static constexpr int MAXC = 80000;

static int W = 720;
static int H = 640;
static int N = 720 * 640;
static int NLAYERS = 2;
static int LN = 2 * 720 * 640;
static int MARGIN = 12;
static int DIRS[8] = {0};

inline int X(int i) { return i % W; }
inline int Y(int i) { return (i % N) / W; }
inline int layer_of(int i) { return i / N; }
inline int idx(int x, int y, int z) { return x + W * y + N * z; }
inline int via_idx(int i) { return NLAYERS * N + (i % N); }
inline bool is_jump(int a, int b) { return a / N != b / N; }

inline int octile(int i, int j) {
    int dx = abs(X(i) - X(j));
    int dy = abs(Y(i) - Y(j));
    return 10 * max(dx, dy) + 4 * min(dx, dy);
}

// Materialized once before starting any seed workers. Keep the full net ID
// (hierarchical KiCad projects can have large numeric identifiers).
struct BaseCell {
    int32_t owner = 0;
    uint32_t void_pen : 31;
    uint32_t neck : 1;
    BaseCell() : void_pen(0), neck(0) {}
    inline void block(int n) { owner = (!owner || owner == n) ? n : -1; }
    inline void penalize(int value) { if (value > int(void_pen)) void_pen = value; }
};

struct CellHot {
    int32_t busy = 0;
    uint16_t soft = 0;
    uint16_t hist = 0;
};

// A negative stamp denotes a closed state in this search. Parent links
// and via history are read only on expansion, never on neighbor rejection.
struct AStarHot {
    int32_t seen = 0;
    int32_t dist = 0;
};

struct Parent {
    uint32_t link;
    int32_t last_via;
    inline int prev() const { return int(link >> 4) - 1; }
    inline int dir() const { return int(link & 15u); }
    inline void set(int prev, int dir, int via) {
        link = (uint32_t(prev + 1) << 4) | uint32_t(dir);
        last_via = via;
    }
};
static_assert(sizeof(BaseCell) == 8 && sizeof(CellHot) == 8);
static_assert(sizeof(AStarHot) == 8 && sizeof(Parent) == 8);

struct RectBox {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int layer_pref = -1;  // -1 = either, 0 = F.Cu, 1 = B.Cu
    int penalty = 0;
    inline bool contains(int x, int y) const {
        return x >= x0 && x <= x1 && y >= y0 && y <= y1;
    }
};

struct HubPt {
    int x = 0, y = 0, z = 0;
};

using Path = vector<int>;

struct Net {
    int id = 0;
    string name;
    int is_pair = 0;
    int is_data = 0;
    int lane_id = -1;
    bool locked = false;
    Path pins;
    size_t receiver_count = 0;
    // Pins are ordered as source, receivers, then any passive components.
    size_t receiver_end() const { return receiver_count + 1; }
    vector<Path> paths;
    vector<RectBox> corridors;
    vector<HubPt> hubs;
    vector<HubPt> checkpoints;
    int escape_vias = -1;
    int guide_radius = 0;
    vector<int> gate_layers;
    bool has_corridor = false;
    int corridor_cache = -1;
    inline bool pair() const { return is_pair != 0; }
    inline bool data() const { return is_data != 0; }
};

static unordered_map<int, int> lane_dqs_octi;
static bool enable_cpp_length_match = false;

struct DiskOffset {
    int dx = 0;
    int dy = 0;
    int r2 = 0;
};

static vector<BaseCell> base_grid;
static unordered_map<int, int> net_id_to_idx;
static unordered_map<string, int> net_name_to_idx;
static vector<RectBox> neck_boxes;
static RectBox global_soft_box;
static bool has_global_soft_box = false;
static vector<DiskOffset> disk;

struct Item {
    int i = 0;
    int g = 0;
};


static bool use_guided = false;
static bool mode_tree = false;
static bool mode_star = false;
static bool mode_corridor = false;
static bool mode_compact = false;
static bool mode_daisy = false;
static bool mode_multidrop = false;

static int global_out_penalty = 8;
static int neck_via_bonus = 0;
static int max_data_vias = 2;
static int max_acc_vias = 4;
static int exact_data_vias = 0;
static int open_r2 = 6;
static int ortho_bias = 0;
static int inner_bonus = 0;
static int data_inner_cost = 0;
static int distance_weight_pct = 0;
static int clean_passes = 6;
static int min_exact_via_dist2 = 100;  // >= 1.0 mm (10 grid cells)

static void init_grid(int w, int h, int margin, int nlayers = 2) {
    if (nlayers < 2 || nlayers > 6) {
        throw runtime_error("NLAYERS out of supported range [2..6]: " + to_string(nlayers));
    }
    W = w;
    H = h;
    N = W * H;
    NLAYERS = nlayers;
    LN = NLAYERS * N;
    MARGIN = margin;
    DIRS[0] = 1;
    DIRS[1] = 1 + W;
    DIRS[2] = W;
    DIRS[3] = W - 1;
    DIRS[4] = -1;
    DIRS[5] = -1 - W;
    DIRS[6] = -W;
    DIRS[7] = 1 - W;
    base_grid.resize(size_t(NLAYERS + 1) * size_t(N));
    disk.clear();
    int max_r2 = max(25, open_r2 + 4);
    int max_r = int(ceil(sqrt(double(max_r2))));
    for (int dx = -max_r; dx <= max_r; ++dx) {
        for (int dy = -max_r; dy <= max_r; ++dy) {
            int r2 = dx * dx + dy * dy;
            if (r2 <= max_r2) {
                disk.push_back({dx, dy, r2});
            }
        }
    }
    for (int i = 0; i < LN; ++i) {
        int x = X(i), y = Y(i);
        if (x < MARGIN || x >= W - MARGIN || y < MARGIN || y >= H - MARGIN) {
            base_grid[i].block(-1);
        }
    }
}

static void rebuild_disk_for_open_r2() {
    disk.clear();
    int max_r2 = max(25, open_r2 + 4);
    int max_r = int(ceil(sqrt(double(max_r2))));
    for (int dx = -max_r; dx <= max_r; ++dx) {
        for (int dy = -max_r; dy <= max_r; ++dy) {
            int r2 = dx * dx + dy * dy;
            if (r2 <= max_r2) {
                disk.push_back({dx, dy, r2});
            }
        }
    }
}

static void mark_neck_boxes() {
    for (const auto &nb : neck_boxes) {
        int x0 = max(0, nb.x0), x1 = min(W - 1, nb.x1);
        int y0 = max(0, nb.y0), y1 = min(H - 1, nb.y1);
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                int i = idx(x, y, 0);
                for (int z = 0; z < NLAYERS; ++z) {
                    base_grid[i + z * N].neck = true;
                }
                base_grid[via_idx(i)].neck = true;
            }
        }
    }
}

struct PendingFixed {
    int layer = 0;
    int owner = -1;
    double ax = 0, ay = 0, bx = 0, by = 0, r = 0;
};

struct PendingVoidRect {
    int layer = 1;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int penalty = 40;
};

struct PendingVoidSeg {
    int layer = 1;
    double ax = 0, ay = 0, bx = 0, by = 0, r = 0.45;
    int penalty = 40;
};

struct PendingVoidPoly {
    int layer = 1;
    int penalty = 40;
    vector<pair<double, double>> pts;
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

static void read_board_file(vector<Net> &nets, const string &board_file, int cli_exact_data_vias, int cli_open_r2,
                            int cli_max_data_vias, int cli_max_acc_vias,
                            int cli_ortho_bias, int cli_inner_bonus) {
    ifstream f(board_file);
    if (!f) {
        throw runtime_error("Cannot open board file: " + board_file);
    }
    bool initialized = false;
    vector<PendingFixed> pending_fixed;
    vector<PendingVoidRect> pending_void_rects;
    vector<PendingVoidSeg> pending_void_segs;
    vector<PendingVoidPoly> pending_void_polys;
    vector<pair<string, RectBox>> pending_corridors;
    vector<pair<string, HubPt>> pending_hubs;

    string tag;
    vector<pair<string, pair<int, int>>> pending_byte_groups;
    while (f >> tag) {
        if (tag == "board") {
            string hdr_line;
            getline(f, hdr_line);
            istringstream hdr(hdr_line);
            int w = 0, h = 0, m = 0, nl = 2;
            if (!(hdr >> w >> h >> m)) {
                throw runtime_error("Malformed board header in " + board_file);
            }
            if (!(hdr >> nl)) {
                nl = 2;
            }
            init_grid(w, h, m, nl);
            initialized = true;
        } else if (tag == "neck") {
            RectBox nb;
            f >> nb.x0 >> nb.y0 >> nb.x1 >> nb.y1;
            neck_boxes.push_back(nb);
        } else if (tag == "softbox") {
            f >> global_soft_box.x0 >> global_soft_box.y0
              >> global_soft_box.x1 >> global_soft_box.y1
              >> global_out_penalty;
            has_global_soft_box = true;
        } else if (tag == "corridor") {
            string nname;
            RectBox cb;
            f >> nname >> cb.x0 >> cb.y0 >> cb.x1 >> cb.y1 >> cb.layer_pref >> cb.penalty;
            pending_corridors.emplace_back(nname, cb);
        } else if (tag == "hub") {
            string nname;
            HubPt hp;
            f >> nname >> hp.x >> hp.y >> hp.z;
            pending_hubs.emplace_back(nname, hp);
        } else if (tag == "fixed") {
            PendingFixed pf;
            f >> pf.layer >> pf.owner >> pf.ax >> pf.ay >> pf.bx >> pf.by >> pf.r;
            pending_fixed.push_back(pf);
        } else if (tag == "void_rect") {
            PendingVoidRect vr;
            f >> vr.layer >> vr.x0 >> vr.y0 >> vr.x1 >> vr.y1 >> vr.penalty;
            pending_void_rects.push_back(vr);
        } else if (tag == "void_seg") {
            PendingVoidSeg vs;
            f >> vs.layer >> vs.ax >> vs.ay >> vs.bx >> vs.by >> vs.r >> vs.penalty;
            pending_void_segs.push_back(vs);
        } else if (tag == "void_poly") {
            PendingVoidPoly vp;
            int count = 0;
            f >> vp.layer >> vp.penalty >> count;
            for (int j = 0; j < count; ++j) {
                double px, py;
                f >> px >> py;
                vp.pts.emplace_back(px * 10.0, py * 10.0);
            }
            if (vp.pts.size() >= 3) {
                pending_void_polys.push_back(move(vp));
            }
        } else if (tag == "exact_data_vias") {
            f >> exact_data_vias;
        } else if (tag == "open_r2") {
            f >> open_r2;
        } else if (tag == "ortho_bias") {
            f >> ortho_bias;
        } else if (tag == "inner_bonus") {
            f >> inner_bonus;
        } else if (tag == "net") {
            if (!initialized) {
                throw runtime_error("board header must appear before net entries");
            }
            Net s;
            int count = 0;
            f >> s.id >> s.name >> s.is_pair >> s.is_data >> count;
            for (int j = 0; j < count; ++j) {
                int x, y, z;
                f >> x >> y >> z;
                x = clamp(x, MARGIN, W - MARGIN - 1);
                y = clamp(y, MARGIN, H - MARGIN - 1);
                z = clamp(z, 0, NLAYERS - 1);
                s.pins.push_back(idx(x, y, z));
            }
            // Older exported boards did not carry a receiver count. Keep
            // their single-tail convention until an explicit record arrives.
            s.receiver_count = s.pins.size() >= 4 ? s.pins.size() - 2 : s.pins.size() - 1;
            int pos = int(nets.size());
            net_id_to_idx[s.id] = pos;
            net_name_to_idx[s.name] = pos;
            nets.push_back(move(s));
        } else if (tag == "receivers") {
            int net_id = 0, count = 0;
            if (!(f >> net_id >> count) || !net_id_to_idx.count(net_id)) {
                throw runtime_error("receivers entry must follow a net");
            }
            Net &s = nets[net_id_to_idx.at(net_id)];
            if (count < 1 || size_t(count) >= s.pins.size()) {
                throw runtime_error("Invalid receiver count on " + s.name);
            }
            s.receiver_count = size_t(count);
        } else if (tag == "guide_path") {
            int nid, radius, layer, count;
            if (!(f >> nid >> radius >> layer >> count) || !net_id_to_idx.count(nid) ||
                radius < 1 || radius > 500 || count < 1 || count > 1024 ||
                layer < -1 || layer >= NLAYERS) throw runtime_error("Invalid guide_path header");
            auto& s = nets[net_id_to_idx.at(nid)];
            if (!s.checkpoints.empty()) throw runtime_error("Duplicate guide_path on " + s.name);
            s.guide_radius = radius;
            for (int i = 0; i < count; ++i) {
                int x, y;
                if (!(f >> x >> y) || x < 0 || x >= W || y < 0 || y >= H)
                    throw runtime_error("Invalid guide_path point on " + s.name);
                s.checkpoints.push_back({x, y, layer});
            }
        } else if (tag == "escape_vias") {
            int nid, vias;
            if (!(f >> nid >> vias) || !net_id_to_idx.count(nid) || vias < 0 || vias > 4)
                throw runtime_error("Invalid escape_vias");
            auto& s = nets[net_id_to_idx.at(nid)];
            if (s.pins.size()!=2 || ((layer_of(s.pins.front())!=layer_of(s.pins.back())) != (vias%2!=0)))
                throw runtime_error("Incompatible escape_vias endpoints");
            s.escape_vias = vias;
        } else if (tag == "guide_layers") {
            int nid, count;
            if (!(f >> nid >> count) || !net_id_to_idx.count(nid) || count < 1 ||
                size_t(count) != nets[net_id_to_idx.at(nid)].checkpoints.size())
                throw runtime_error("Invalid guide_layers header");
            auto& gates = nets[net_id_to_idx.at(nid)].gate_layers;
            if (!gates.empty()) throw runtime_error("Duplicate guide_layers");
            for (int i=0; i<count; ++i) {
                int z;
                if (!(f >> z) || z < -1 || z >= NLAYERS) throw runtime_error("Invalid guide layer");
                gates.push_back(z);
            }
        } else if (tag == "byte_group") {
            string nname;
            int lid = -1, dqs_octi = 0;
            f >> nname >> lid >> dqs_octi;
            pending_byte_groups.push_back({nname, {lid, dqs_octi}});
        } else if (tag == "via_caps") {
            f >> max_data_vias >> max_acc_vias;
        } else {
            string rest;
            getline(f, rest);
        }
    }
    if (!initialized) {
        throw runtime_error("Missing board header in " + board_file);
    }
    if (cli_exact_data_vias >= 0) exact_data_vias = cli_exact_data_vias;
    if (cli_open_r2 >= 0) open_r2 = cli_open_r2;
    if (cli_max_data_vias >= 0) max_data_vias = cli_max_data_vias;
    if (cli_max_acc_vias >= 0) max_acc_vias = cli_max_acc_vias;
    if (cli_ortho_bias >= 0) ortho_bias = cli_ortho_bias;
    if (cli_inner_bonus >= 0) inner_bonus = cli_inner_bonus;
    rebuild_disk_for_open_r2();
    mark_neck_boxes();

    // Stamp all soft reference-plane void penalties (e.g., In2.Cu voids -> B.Cu penalty)
    for (const auto &vr : pending_void_rects) {
        const bool all_sig = (vr.layer == -1) || (NLAYERS == 2 && vr.layer == 2);
        int x0 = max(0, vr.x0), x1 = min(W - 1, vr.x1);
        int y0 = max(0, vr.y0), y1 = min(H - 1, vr.y1);
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                for (int z = 0; z < NLAYERS; ++z) {
                    if (all_sig || vr.layer == z) {
                        int qi = idx(x, y, z);
                        base_grid[qi].penalize(vr.penalty);
                    }
                }
            }
        }
    }
    for (const auto &vs : pending_void_segs) {
        const bool all_sig = (vs.layer == -1) || (NLAYERS == 2 && vs.layer == 2);
        double ax = vs.ax * 10.0, ay = vs.ay * 10.0;
        double bx = vs.bx * 10.0, by = vs.by * 10.0;
        double r = vs.r * 10.0;
        double dx = bx - ax, dy = by - ay;
        double len2 = dx * dx + dy * dy + 1e-9;
        int ix0 = max(0, int(floor(min(ax, bx) - r)));
        int ix1 = min(W - 1, int(ceil(max(ax, bx) + r)));
        int iy0 = max(0, int(floor(min(ay, by) - r)));
        int iy1 = min(H - 1, int(ceil(max(ay, by) + r)));
        for (int y = iy0; y <= iy1; ++y) {
            for (int x = ix0; x <= ix1; ++x) {
                double t = clamp(((x - ax) * dx + (y - ay) * dy) / len2, 0.0, 1.0);
                double d = hypot(x - ax - t * dx, y - ay - t * dy);
                if (d <= r) {
                    for (int z = 0; z < NLAYERS; ++z) {
                        if (all_sig || vs.layer == z) {
                            int qi = idx(x, y, z);
                            base_grid[qi].penalize(vs.penalty);
                        }
                    }
                }
            }
        }
    }
    for (const auto &vp : pending_void_polys) {
        const bool all_sig = (vp.layer == -1) || (NLAYERS == 2 && vp.layer == 2);
        double minx = 1e9, miny = 1e9, maxx = -1e9, maxy = -1e9;
        for (const auto &[px, py] : vp.pts) {
            minx = min(minx, px); maxx = max(maxx, px);
            miny = min(miny, py); maxy = max(maxy, py);
        }
        int ix0 = max(0, int(floor(minx)));
        int ix1 = min(W - 1, int(ceil(maxx)));
        int iy0 = max(0, int(floor(miny)));
        int iy1 = min(H - 1, int(ceil(maxy)));
        for (int y = iy0; y <= iy1; ++y) {
            for (int x = ix0; x <= ix1; ++x) {
                if (point_in_poly(double(x), double(y), vp.pts)) {
                    for (int z = 0; z < NLAYERS; ++z) {
                        if (all_sig || vp.layer == z) {
                            int qi = idx(x, y, z);
                            base_grid[qi].penalize(vp.penalty);
                        }
                    }
                }
            }
        }
    }

    // Stamp all fixed obstacles (pads, existing power/ground vias, support traces)
    for (const auto &pf : pending_fixed) {
        const bool is_all_layers = (pf.layer == -1) || (NLAYERS == 2 && pf.layer == 2);
        const bool is_via_only = (pf.layer == -2) || (NLAYERS == 2 && pf.layer == 3);
        double ax = pf.ax * 10.0, ay = pf.ay * 10.0;
        double bx = pf.bx * 10.0, by = pf.by * 10.0;
        double r = pf.r * 10.0;
        double dx = bx - ax, dy = by - ay;
        double len2 = dx * dx + dy * dy + 1e-9;
        int ix0 = max(0, int(floor(min(ax, bx) - r - 5.0)));
        int ix1 = min(W - 1, int(ceil(max(ax, bx) + r + 5.0)));
        int iy0 = max(0, int(floor(min(ay, by) - r - 5.0)));
        int iy1 = min(H - 1, int(ceil(max(ay, by) + r + 5.0)));
        for (int y = iy0; y <= iy1; ++y) {
            for (int x = ix0; x <= ix1; ++x) {
                int i = idx(x, y, 0);
                double t = clamp(((x - ax) * dx + (y - ay) * dy) / len2, 0.0, 1.0);
                double d = hypot(x - ax - t * dx, y - ay - t * dy) - r;
                if (d < (is_all_layers ? 3.02 : 3.04)) {
                    base_grid[via_idx(i)].block(-1);
                }
                if (is_via_only) {
                    continue;
                }
                double gap = (base_grid[i].neck ? 0.44 : 0.70) + (is_all_layers ? 1.00 : 0.90);
                if (d < gap - 1e-6) {
                    if (is_all_layers) {
                        for (int z = 0; z < NLAYERS; ++z) {
                            base_grid[i + z * N].block(pf.owner);
                        }
                    } else if (pf.layer >= 0 && pf.layer < NLAYERS) {
                        base_grid[i + pf.layer * N].block(pf.owner);
                    }
                }
            }
        }
    }

    for (const auto &[nname, cb] : pending_corridors) {
        auto it = net_name_to_idx.find(nname);
        if (it != net_name_to_idx.end()) {
            nets[it->second].corridors.push_back(cb);
            nets[it->second].has_corridor = true;
        }
    }
    for (const auto &[nname, hp] : pending_hubs) {
        auto it = net_name_to_idx.find(nname);
        if (it != net_name_to_idx.end()) {
            nets[it->second].hubs.push_back(hp);
        }
    }
    for (const auto &[nname, bg] : pending_byte_groups) {
        auto it = net_name_to_idx.find(nname);
        if (it != net_name_to_idx.end()) {
            nets[it->second].lane_id = bg.first;
            if (bg.second > 0) {
                lane_dqs_octi[bg.first] = max(lane_dqs_octi[bg.first], bg.second);
            }
        }
    }
    if (nets.empty()) {
        throw runtime_error("No nets loaded from " + board_file);
    }
}

#if XP_SIMD_NEON
// The compact A* loop reads four consecutive 8-byte records from each
// neighboring row. Fall back to the portable kernel for other bit layouts.
static bool has_compact_grid_layout() {
    BaseCell fixed;
    fixed.neck = true;
    fixed.void_pen = 7;
    CellHot hot{0, 3, 5};
    uint32_t f[2], h[2];
    memcpy(f, &fixed, sizeof(f));
    memcpy(h, &hot, sizeof(h));
    return f[1] == 0x80000007u && h[1] == 0x00050003u;
}

struct CompactMoves {
    int cost[2][9][8];

    void init(int bend, bool strict) {
        for (int z = 0; z < 2; ++z) {
            for (int dir = 0; dir < 9; ++dir) {
                for (int d = 0; d < 8; ++d) {
                    int bias = max(0, ortho_bias);
                    int v = (d & 1) ? 14 + bias / 3 : 10 + ((d / 2 % 2) != z ? bias : 0);
                    if (dir != 8 && d != dir) {
                        int delta = abs(dir - d);
                        v += bend;
                        if (delta == 2 || delta == 6) v += strict ? 650 : 85;
                        if (delta > 2 && delta < 6) v += 400;
                    }
                    cost[z][dir][d] = v;
                }
            }
        }
    }

    // Clockwise groups of four directions. Bottom row reversed with
    // east in lane 0, then top row with west in lane 0.
    template <bool bottom, typename Cell>
    static XP_FORCEINLINE int32x4x2_t neighbors(const Cell *center) {
        const int offset = bottom ? W - 1 : -W - 2;
        const int middle = bottom ? 1 : -1;
        int32x4_t words[2];
        memcpy(words, center + offset, sizeof(words));
        int32x4x2_t lanes = {{vuzp1q_s32(words[0], words[1]), vuzp2q_s32(words[0], words[1])}};
        if constexpr (bottom) {
            for (auto &v : lanes.val) {
                auto swapped = vrev64q_s32(v);
                v = vextq_s32(swapped, swapped, 2);
            }
        }
        int32_t side[2];
        memcpy(side, center + middle, sizeof(side));
        lanes.val[0] = vsetq_lane_s32(side[0], lanes.val[0], 0);
        lanes.val[1] = vsetq_lane_s32(side[1], lanes.val[1], 0);
        return lanes;
    }

    template <bool bottom>
    static XP_FORCEINLINE unsigned relax(
        const AStarHot *states, const BaseCell *fixed, const CellHot *cells,
        const int *steps, int common, int owner, int stamp, int void_limit,
        int outer_extra, bool strict, int pressure, int spread, int *scores
    ) {
        const auto base = neighbors<bottom>(fixed);
        const auto hot = neighbors<bottom>(cells);
        const auto state = neighbors<bottom>(states);
        const auto zero = vdupq_n_s32(0);
        auto open = vorrq_u32(vceqq_s32(base.val[0], zero), vceqq_s32(base.val[0], vdupq_n_s32(owner)));
        const auto busy = vmvnq_u32(vceqq_s32(hot.val[0], zero));
        const auto neck = vcltq_s32(base.val[1], zero);
        const auto soft = vandq_s32(hot.val[1], vdupq_n_s32(65535));
        const auto hist = vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(hot.val[1]), 16));
        auto value = vminq_s32(vandq_s32(base.val[1], vdupq_n_s32(0x7fffffff)), vdupq_n_s32(void_limit));
        auto spread_mask = vbicq_u32(vcgtq_s32(soft, zero), neck);
        value = vaddq_s32(value, vandq_s32(vreinterpretq_s32_u32(spread_mask), vdupq_n_s32(spread)));
        value = vaddq_s32(value, vbicq_s32(vdupq_n_s32(outer_extra), vreinterpretq_s32_u32(neck)));
        if (strict) {
            open = vbicq_u32(open, busy);
            value = vaddq_s32(value, vminq_s32(vdupq_n_s32(40), vshlq_n_s32(soft, 1)));
        } else {
            value = vaddq_s32(value, hist);
            value = vaddq_s32(value, vandq_s32(vdupq_n_s32(pressure), vreinterpretq_s32_u32(busy)));
        }
        const auto total = vaddq_s32(vdupq_n_s32(common), vaddq_s32(value, vld1q_s32(steps)));
        const auto closed = vceqq_s32(state.val[0], vdupq_n_s32(-stamp));
        const auto worse = vandq_u32(vceqq_s32(state.val[0], vdupq_n_s32(stamp)),
                                     vcleq_s32(state.val[1], total));
        const auto improve = vbicq_u32(open, vorrq_u32(closed, worse));
        vst1q_s32(scores, total);
        constexpr uint32_t weights[4] = {1, 2, 4, 8};
        return vaddvq_u32(vandq_u32(improve, vld1q_u32(weights)));
    }
};
#endif

// One instance per seed. Only the input raster, routing rules and lookup
// tables are shared, and are frozen before any background worker starts.
struct RouteWorker {
    vector<CellHot> cells;
    vector<AStarHot> astar;
    vector<Parent> parents;
    vector<int> targets;
    vector<int> target_base_vias;
    vector<int> self_soft_pen;
    vector<vector<int>> corridor_costs;
    int self_soft_id = 0;
    bool post_converge_soft_fwd = false;
    vector<Net> nets;
    xp::XpBitmaskDialPQ<Item, MAXC> frontier;
    int search_id = 0;
    int pressure = 0;
    int via_cost = 0;
    int bend_cost = 0;
    int spread_cost = 0;
    int astar_layers = 0;
    int current_iter = 0;
    int last_nc = 999;
    array<int, 5> best_score = {1000000000, 0, 0, 0, 0};
    long long explored = 0;
    ostringstream log;

    RouteWorker(const vector<Net> &initial) : nets(initial) {
        cells.resize(base_grid.size());
        astar_layers = 0;
        ensure_astar_layers(1);
        targets.assign(size_t(LN), 0);
        target_base_vias.assign(size_t(LN), 0);
        self_soft_pen.assign(size_t(LN), 0);
        // Each bundle can reuse its distance field during rip-up. Bound
        // total storage per worker even if every signal has its own guide.
        auto same = [](const RectBox& a, const RectBox& b) {
            return a.x0 == b.x0 && a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1 &&
                   a.layer_pref == b.layer_pref && a.penalty == b.penalty;
        };
        for (size_t i=0; i<nets.size(); ++i) {
            auto& net=nets[i];
            net.corridor_cache=-1;
            const auto& boxes=net.corridors;
            if (boxes.size()<2) continue;
            for (size_t j=0;j<i;++j) {
                const auto& other=nets[j].corridors;
                if (equal(boxes.begin(),boxes.end(),other.begin(),other.end(),same)) {
                    net.corridor_cache=nets[j].corridor_cache;
                    break;
                }
            }
            if (net.corridor_cache<0 && size_t(LN)*(corridor_costs.size()+1)<=8*1024*1024) {
                net.corridor_cache=int(corridor_costs.size());
                corridor_costs.emplace_back(size_t(LN),-1);
            }
        }
    }

    void ensure_astar_layers(int req_layers) {
        if (req_layers <= astar_layers) return;
        astar_layers = req_layers;
        const size_t count = size_t(astar_layers) * size_t(LN);
        if (count >= (1u << 28)) throw runtime_error("A* grid exceeds packed parent capacity (" +
            to_string(LN) + " cells, " + to_string(req_layers) + " jump states)");
        astar.assign(count, AStarHot{});
        parents.resize(count);
    }

    void stamp_path(const Path &path, int sign) {
        const bool corr_mode = mode_corridor;
        const int open_trace_r2 = max(4, open_r2);
        const int via_busy_open = (open_r2 > 6) ? max(16, open_r2 + 2) : (corr_mode ? 14 : 12);
        const int hole_open = corr_mode ? 14 : 12;
        for (size_t j = 0; j < path.size(); ++j) {
            int i = path[j];
            int bx = X(i), by = Y(i), bz = layer_of(i);
            bool hole = j > 0 && is_jump(path[j - 1], i);
            bool i_neck = base_grid[i].neck;
            int soft_r = i_neck ? 8 : max(19, open_r2 + 9);
            for (const auto &off : disk) {
                int qx = bx + off.dx;
                int qy = by + off.dy;
                if (qx < 0 || qx >= W || qy < 0 || qy >= H) {
                    continue;
                }
                int q = idx(qx, qy, bz);
                int r = off.r2;
                bool either_neck = i_neck || base_grid[q].neck;
                if (r < (either_neck ? 4 : open_trace_r2)) {
                    cells[q].busy += sign;
                }
                if (r < soft_r) {
                    cells[q].soft += sign;
                }
                if (r < (either_neck ? 12 : via_busy_open)) {
                    cells[via_idx(q)].busy += sign;
                }
                if (hole) {
                    if (r < (either_neck ? 12 : hole_open)) {
                        int base_xy = q % N;
                        for (int z = 0; z < NLAYERS; ++z) {
                            cells[base_xy + z * N].busy += sign;
                        }
                    }
                    if (r < 25) {
                        cells[via_idx(q)].busy += sign;
                    }
                }
            }
        }
    }

    void stamp_net(const Net &s, int sign) {
        for (const auto &p : s.paths) {
            stamp_path(p, sign);
        }
    }

    void load_routes(const string &filename, bool locked_only) {
        ifstream f(filename);
        if (!f) {
            throw runtime_error("Missing input route file: " + filename);
        }
        string line;
        int loaded_paths = 0;
        while (getline(f, line)) {
            if (line.empty()) continue;
            istringstream in(line);
            string name;
            if (!(in >> name)) continue;
            auto it = net_name_to_idx.find(name);
            if (it == net_name_to_idx.end()) {
                throw runtime_error("Unknown net in route file: " + name);
            }
            Net &s = nets[it->second];
            if (!locked_only && use_guided && s.locked) {
                continue;
            }
            Path p;
            int x, y, z;
            while (in >> x >> y >> z) {
                if (x < 0 || x >= W || y < 0 || y >= H || z < 0 || z >= NLAYERS) {
                    throw runtime_error("Route point outside board bounds for net " + name);
                }
                int i = idx(x, y, z);
                if (!p.empty() && is_jump(p.back(), i) && (p.back() % N) != (i % N)) {
                    throw runtime_error("Invalid via jump in net " + name);
                }
                if (!p.empty() && !is_jump(p.back(), i)) {
                    int dx = x - X(p.back());
                    int dy = y - Y(p.back());
                    if (dx == 0 && dy == 0) continue;
                    if (dx && dy && abs(dx) != abs(dy)) {
                        throw runtime_error("Non-octilinear locked segment in net " + name);
                    }
                    int m = max(abs(dx), abs(dy));
                    int sx = dx / m, sy = dy / m;
                    for (int k = 1; k < m; ++k) {
                        p.push_back(idx(X(p.back()) + sx, Y(p.back()) + sy, z));
                    }
                }
                p.push_back(i);
            }
            if (p.size() < 2) continue;
            if (locked_only) {
                s.locked = true;
            }
            s.paths.push_back(move(p));
            ++loaded_paths;
        }

        if (locked_only) {
            for (auto &s : nets) {
                if (!s.locked || s.paths.empty()) continue;
                stamp_net(s, 1);
                for (const auto &path : s.paths) {
                    for (size_t j = 0; j < path.size(); ++j) {
                        int i = path[j];
                        int bx = X(i), by = Y(i), bz = layer_of(i);
                        bool hole = j > 0 && is_jump(path[j - 1], i);
                        for (const auto &off : disk) {
                            int qx = bx + off.dx, qy = by + off.dy;
                            if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
                            int q = idx(qx, qy, bz);
                            bool q_neck = base_grid[q].neck;
                            int lock_r2 = q_neck ? 4 : max(6, open_r2);
                            if (off.r2 < lock_r2) {
                                base_grid[q].block(-1);
                            }
                            if (off.r2 < 14) {
                                base_grid[via_idx(q)].block(-1);
                            }
                            if (hole) {
                                if (off.r2 < 14) {
                                    int base_xy = q % N;
                                    for (int z = 0; z < NLAYERS; ++z) {
                                        base_grid[base_xy + z * N].block(-1);
                                    }
                                }
                                if (off.r2 < 25) {
                                    base_grid[via_idx(q)].block(-1);
                                }
                            }
                        }
                    }
                }
            }
            log << "locked_paths=" << loaded_paths << endl;
        } else {
            for (auto &s : nets) {
                if (use_guided && s.locked) continue;
                if (!s.paths.empty()) {
                    stamp_net(s, 1);
                }
            }
        }
    }

    inline int corridor_penalty_for(const Net &net, int x, int y, int z) {
        if (!net.has_corridor) return 0;
        const int cell = idx(x, y, z);
        int* cache = net.corridor_cache<0 ? nullptr : corridor_costs[net.corridor_cache].data();
        if (cache && cache[cell]>=0) return cache[cell];
        int best = INF_COST;
        for (const auto &cb : net.corridors) {
            int lp = (cb.layer_pref >= 0 && cb.layer_pref != z) ? (cb.penalty / 2) : 0;
            if (cb.contains(x, y)) {
                best = min(best, lp);
            } else {
                double dx = x < cb.x0 ? double(cb.x0 - x) : (x > cb.x1 ? double(x - cb.x1) : 0.0);
                double dy = y < cb.y0 ? double(cb.y0 - y) : (y > cb.y1 ? double(y - cb.y1) : 0.0);
                double r = hypot(dx, dy);  // smooth radial displacement (0.10 mm units)
                double spring = (r * double(cb.penalty)) / 24.0 + (r * r) / 160.0;
                int pen = lp + min(cb.penalty * 2, int(lround(spring)));
                best = min(best, pen);
            }
        }
        best = best == INF_COST ? 0 : best;
        if (cache) cache[cell] = best;
        return best;
    }

    inline bool net_requires_exact_vias(const Net &s) {
        if (exact_data_vias <= 0 || s.locked || !s.data() || s.pins.size() != 2) return false;
        return (layer_of(s.pins[0]) != layer_of(s.pins[1])) == ((exact_data_vias & 1) != 0);
    }

    inline int count_net_vias(const Net &s) {
        int holes = 0;
        for (const auto &p : s.paths) {
            for (size_t j = 1; j < p.size(); ++j) {
                if (is_jump(p[j - 1], p[j])) ++holes;
            }
        }
        return holes;
    }

    inline bool net_satisfies_exact_via_spacing(const Net &s, int min_dist2) {
        if (min_dist2 <= 0) return true;
        vector<int> vcells;
        for (const auto &p : s.paths) {
            for (size_t j = 1; j < p.size(); ++j) {
                if (is_jump(p[j - 1], p[j])) {
                    int vc = p[j] % N;
                    for (int prev_vc : vcells) {
                        int dx = X(vc) - X(prev_vc);
                        int dy = Y(vc) - Y(prev_vc);
                        if (dx * dx + dy * dy < min_dist2) return false;
                    }
                    vcells.push_back(vc);
                }
            }
        }
        return true;
    }

    // Compute exact min-via distance from every node in `paths` to each sink in `sink_pins`
    // present in `paths`, returning a map node -> max_{sink} vias(node -> sink).
    unordered_map<int, int> compute_max_vias_to_sinks(
        const vector<Path> &paths,
        const vector<int> &sink_pins
    ) {
        unordered_map<int, vector<pair<int, int>>> adj;
        unordered_set<int> nodes;
        for (const auto &p : paths) {
            for (size_t j = 0; j < p.size(); ++j) {
                nodes.insert(p[j]);
                if (j > 0) {
                    int a = p[j - 1], b = p[j];
                    int w = is_jump(a, b) ? 1 : 0;
                    adj[a].emplace_back(b, w);
                    adj[b].emplace_back(a, w);
                }
            }
        }
        unordered_map<int, int> max_v;
        for (int sink : sink_pins) {
            if (!nodes.count(sink)) continue;
            unordered_map<int, int> dist;
            deque<int> dq;
            dist[sink] = 0;
            dq.push_front(sink);
            while (!dq.empty()) {
                int u = dq.front();
                dq.pop_front();
                int du = dist[u];
                auto it = adj.find(u);
                if (it == adj.end()) continue;
                for (const auto &[v, w] : it->second) {
                    int nd = du + w;
                    auto vit = dist.find(v);
                    if (vit == dist.end() || nd < vit->second) {
                        dist[v] = nd;
                        if (w == 0) dq.push_front(v);
                        else dq.push_back(v);
                    }
                }
            }
            for (const auto &[u, d] : dist) {
                auto mit = max_v.find(u);
                if (mit == max_v.end() || d > mit->second) {
                    max_v[u] = d;
                }
            }
        }
        return max_v;
    }

    int compute_net_max_path_vias(const Net &s, bool include_passive_tail = true) {
        if (s.paths.empty() || s.pins.size() < 2) return 0;
        vector<int> sinks;
        size_t end_idx = include_passive_tail ? s.pins.size() : s.receiver_end();
        for (size_t j = 1; j < end_idx; ++j) sinks.push_back(s.pins[j]);
        auto vmap = compute_max_vias_to_sinks(s.paths, sinks);
        auto it = vmap.find(s.pins[0]);
        return (it == vmap.end()) ? 0 : it->second;
    }

    inline int dist2_2d(int a, int b) {
        int dx = X(a) - X(b);
        int dy = Y(a) - Y(b);
        return dx * dx + dy * dy;
    }

    inline bool compute_flyby_chain_axis(
        const Net &s,
        double &dx_u,
        double &dy_u,
        double &max_dram_proj
    ) {
        if (s.receiver_count < 2) return false;
        size_t k_last = s.receiver_count;
        int p_first = s.pins[1];
        int p_last = s.pins[k_last];
        double vx = double(X(p_last) - X(p_first));
        double vy = double(Y(p_last) - Y(p_first));
        double span = hypot(vx, vy);
        if (span <= 60.0) return false;
        dx_u = vx / span;
        dy_u = vy / span;
        max_dram_proj = -1e18;
        for (size_t j = 1; j <= k_last; ++j) {
            double pj = double(X(s.pins[j])) * dx_u + double(Y(s.pins[j])) * dy_u;
            if (pj > max_dram_proj) max_dram_proj = pj;
        }
        return true;
    }

    bool net_has_flyby_backtap_or_wrap(const Net &s) {
        if (mode_tree || mode_star || mode_multidrop || s.locked || s.data() ||
            s.receiver_count < 2 || s.paths.size() < 2) {
            return false;
        }
        int ctrl_pin = s.pins[0], first_dram_pin = s.pins[1];
        ++self_soft_id;
        auto mark3x3 = [&](int c) {
            int cx = X(c), cy = Y(c), cz = layer_of(c);
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = cx + dx, ny = cy + dy;
                    if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                        int qc = idx(nx, ny, cz);
                        if (dist2_2d(qc, first_dram_pin) > 2025) {
                            self_soft_pen[qc] = self_soft_id;
                        }
                    }
                }
            }
        };
        for (size_t pi = 0; pi + 1 < s.paths.size(); ++pi) {
            for (int c : s.paths[pi]) {
                if (dist2_2d(c, first_dram_pin) > 2025) mark3x3(c);
            }
        }
        double fly_dx = 1.0, fly_dy = 0.0, max_dram_proj = 0.0;
        const bool has_axis = compute_flyby_chain_axis(s, fly_dx, fly_dy, max_dram_proj);
        const double ctrl_proj = double(X(ctrl_pin)) * fly_dx + double(Y(ctrl_pin)) * fly_dy;
        const double wrap_proj = has_axis ? max(ctrl_proj + 80.0, max_dram_proj + 25.0) : 1e18;
        for (int c : s.paths.back()) {
            if (self_soft_pen[c] == self_soft_id) return true;
            if (has_axis && (double(X(c)) * fly_dx + double(Y(c)) * fly_dy) > wrap_proj) return true;
        }
        return false;
    }

    Path connect_nodes(const Net &net, const Path &roots, int goal, bool strict,
                              int exact_jumps = -1, int max_jumps = -1,
                              const vector<int> *root_init_jumps = nullptr,
                              int min_via_dist2 = 0,
                              int soft_jump_cap = -1,
                              int soft_jump_pen = 0,
                              int max_exp = -1,
                              bool use_self_soft = false, int gate_radius = 0,
                              bool avoid_prefix = false, int gate_layer = -1) {
        ++search_id;
        const int ln = LN;
        int req_layers = 1;
        if (exact_jumps >= 0) req_layers = max(req_layers, exact_jumps + 1);
        if (max_jumps >= 0) req_layers = max(req_layers, max_jumps + 1);
        if (root_init_jumps != nullptr) {
            for (int rj : *root_init_jumps) {
                req_layers = max(req_layers, rj + 1);
            }
        }
        if (req_layers > 1) ensure_astar_layers(req_layers);

        const bool use_jump_state = (exact_jumps >= 0 || max_jumps >= 0 || root_init_jumps != nullptr);
        const bool goal_is_ctrl = (!net.pins.empty() && goal == net.pins[0]);
        const bool can_invert_capped = (exact_jumps < 0 && max_jumps >= 0 && root_init_jumps != nullptr &&
                                        (mode_corridor || mode_compact) && !mode_tree && !mode_star &&
                                        goal_is_ctrl);
        const bool invert = can_invert_capped ||
                            (!use_jump_state && (mode_corridor || mode_compact) && !mode_tree && !mode_star &&
                             goal_is_ctrl);
        double fly_dx = 1.0, fly_dy = 0.0, max_dram_proj = 0.0;
        const bool soft_ctrl_to_first = (use_self_soft && !net.data() && goal_is_ctrl &&
                                         compute_flyby_chain_axis(net, fly_dx, fly_dy, max_dram_proj));
        const double goal_proj = double(X(goal)) * fly_dx + double(Y(goal)) * fly_dy;
        const double soft_proj_lim = soft_ctrl_to_first ? max(goal_proj + 55.0, max_dram_proj) : 1e18;
        // Tighten max_jumps for inverted capped search so A* never explores unreachable jump layers.
        int orig_max_jumps = max_jumps;
        if (can_invert_capped) {
            int min_bv = INF_COST;
            for (size_t ri = 0; ri < roots.size(); ++ri) {
                int bv = (root_init_jumps != nullptr && ri < root_init_jumps->size()) ? (*root_init_jumps)[ri] : 0;
                min_bv = min(min_bv, bv);
            }
            if (min_bv < INF_COST) {
                max_jumps = max(0, orig_max_jumps - min_bv);
            }
        }
        int focus = invert ? roots.front() : goal;
        if (invert) {
            for (size_t ri = 0; ri < roots.size(); ++ri) {
                targets[roots[ri]] = search_id;
                target_base_vias[roots[ri]] = (root_init_jumps != nullptr && ri < root_init_jumps->size())
                                                  ? (*root_init_jumps)[ri]
                                                  : 0;
            }
        } else {
            targets[goal] = search_id;
            target_base_vias[goal] = 0;
        }

        frontier.clear();

        auto push = [&](int cell, int j, int g, int prev_state, int dir, int last_via, int h = -1) {
            int st = cell + j * ln;
            AStarHot &node = astar[st];
            if (node.seen == search_id && node.dist <= g) return;
            node = {search_id, g};
            parents[st].set(prev_state, dir, last_via);
            int rem_j = (exact_jumps >= 0 && j < exact_jumps) ? (exact_jumps - j) : 0;
            int est = (h < 0 ? octile(cell, focus) : h) +
                      (!invert && rem_j == 0 && (!gate_radius || gate_layer>=0) && is_jump(cell, goal)
                       ? via_cost : 0);
            int h_total = rem_j * via_cost + (distance_weight_pct > 0
                        ? est * distance_weight_pct / 100
                        : est + (strict ? 0 : (mode_corridor ? est / 3 : est / 5)));
            int key = min(MAXC - 1, g + h_total);
            if (key < 0) key = 0;
            frontier.push(key, {st, g});
        };

        if (invert) {
            push(goal, 0, 0, -1, 8, -1);
        } else {
            for (size_t ri = 0; ri < roots.size(); ++ri) {
                int j0 = (root_init_jumps != nullptr && ri < root_init_jumps->size()) ? (*root_init_jumps)[ri] : 0;
                if (max_jumps >= 0 && j0 > max_jumps) continue;
                if (exact_jumps >= 0 && j0 > exact_jumps) continue;
                push(roots[ri], j0, 0, -1, 8, -1);
            }
        }

        // Let an escape form before large plane-void penalties force costly
        // detours. Strict refinement always uses the full requested penalty.
#if XP_SIMD_NEON
        // The packed kernel has no per-net or self-crossing penalties.
        // The two-cell border keeps vector loads in bounds, even at corners.
        const bool packed = mode_compact && !net.has_corridor && !use_self_soft && !avoid_prefix &&
                            MARGIN >= 2 && has_compact_grid_layout();
        CompactMoves moves;
        if (packed) moves.init(bend_cost, strict);
        const int fx = X(focus), fy = Y(focus);
#endif
        const int void_limit = strict ? numeric_limits<int>::max() : 12 + current_iter;
        int local_exp = 0;
        while (!frontier.empty()) {
            auto [st, g] = frontier.pop_min();
            AStarHot &a = astar[st];
            if (a.dist != g || a.seen == -search_id) continue;
            int i = use_jump_state ? (st % ln) : st;
            int cur_j = use_jump_state ? (st / ln) : 0;
            bool hit_target = (targets[i] == search_id ||
                               (gate_radius && dist2_2d(i, goal) <= gate_radius * gate_radius)) &&
                              (exact_jumps < 0 || cur_j == exact_jumps) &&
                              (gate_layer < 0 || layer_of(i) == gate_layer) &&
                              (!can_invert_capped || (cur_j + target_base_vias[i] <= orig_max_jumps));
            if (hit_target) {
                Path ans;
                int cur = st;
                while (cur >= 0) {
                    ans.push_back(use_jump_state ? (cur % ln) : cur);
                    cur = parents[cur].prev();
                }
                if (!invert) reverse(ans.begin(), ans.end());
                return ans;
            }
            a.seen = -search_id;
            ++explored;
            if (max_exp > 0 && ++local_exp > max_exp) {
                return {};
            }

            int ix = X(i), iy = Y(i), iz = layer_of(i);
            bool out_soft = has_global_soft_box && !global_soft_box.contains(ix, iy);
#if XP_SIMD_NEON
            if (packed) {
                const int *steps = moves.cost[iz & 1][parents[st].dir()];
                const bool inner = iz > 0 && iz < NLAYERS - 1;
                const int common = g + (out_soft ? global_out_penalty : 0) +
                    (inner && net.data() ? max(0, data_inner_cost) : 0);
                const int outer = !inner && NLAYERS > 2 ? max(0, inner_bonus) : 0;
                alignas(32) int scores[8];
                const auto lo = CompactMoves::relax<true>(
                    astar.data() + st, base_grid.data() + i, cells.data() + i,
                    steps, common, net.id, search_id, void_limit, outer,
                    strict, pressure, spread_cost, scores);
                const auto hi = CompactMoves::relax<false>(
                    astar.data() + st, base_grid.data() + i, cells.data() + i,
                    steps + 4, common, net.id, search_id, void_limit, outer,
                    strict, pressure, spread_cost, scores + 4);
                static constexpr int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
                static constexpr int dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
                for (auto mask = lo | (hi << 4); mask; mask &= mask - 1) {
                    const int d = int(xp::ctz64(mask));
                    int ax = abs(ix + dx[d] - fx), ay = abs(iy + dy[d] - fy);
                    push(i + DIRS[d], cur_j, scores[d], st, d, parents[st].last_via,
                         10 * max(ax, ay) + 4 * min(ax, ay));
                }
            } else
#endif
            {
                // Gather dynamic penalties in direction order. Preserve A* tie order
                // by committing the valid lanes from least to most significant bit.
                xp::XpOctiNeighborIn in{};
                for (int d = 0; d < 8; ++d) {
                    int q = i + DIRS[d];
                    if (q < 0 || q >= ln || astar[q + cur_j * ln].seen == -search_id ||
                        (avoid_prefix && self_soft_pen[q] == self_soft_id)) {
                        in.done[d] = 1;
                        continue;
                    }
                    const auto &fixed = base_grid[q];
                    const auto &c = cells[q];
                    in.owner[d] = fixed.owner;
                    in.busy[d] = c.busy;
                    in.hist[d] = c.hist;
                    in.soft[d] = c.soft;
                    in.neck[d] = fixed.neck;
                    int cost = min(int(fixed.void_pen), void_limit);
                    if (data_inner_cost > 0 && net.data() && iz > 0 && iz < NLAYERS - 1) {
                        cost += data_inner_cost;
                    } else if (inner_bonus > 0 && NLAYERS > 2 && !fixed.neck && (iz == 0 || iz == NLAYERS - 1)) {
                        cost += inner_bonus;
                    }
                    if (mode_compact) {
                        if (out_soft) cost += global_out_penalty;
                        if (strict) cost += min(40, 2 * c.soft);
                    }
                    if (mode_corridor) {
                        if (out_soft) cost += max(20, global_out_penalty * 4);
                        if (c.soft && !fixed.neck) cost += 2;
                    }
                    if (net.has_corridor) cost += corridor_penalty_for(net, X(q), Y(q), iz);
                    if (use_self_soft) {
                        if (self_soft_pen[q] == self_soft_id) cost += 260;
                        if (soft_ctrl_to_first) {
                            double pq = double(X(q)) * fly_dx + double(Y(q)) * fly_dy;
                            if (pq > soft_proj_lim) {
                                cost += net.has_corridor
                                    ? min(90, 14 + int((pq - soft_proj_lim) / 1.8))
                                    : min(28, 6 + int((pq - soft_proj_lim) / 3.0));
                            }
                        }
                    }
                    in.lut_pen[d] = cost;
                }
                xp::XpOctiNeighborOut out;
                const xp::XpOctiParams params{
                    g, parents[st].dir(), iz, X(focus), Y(focus), net.id, strict, pressure,
                    bend_cost, strict ? 650 : 85, 400, max(0, ortho_bias), spread_cost, 0,
                    MARGIN, W - MARGIN - 1, MARGIN, H - MARGIN - 1,
                };
                xp::xp_octilinear_eval8_simd(ix, iy, params, in, out);
                for (auto mask = out.valid_mask; mask; mask &= mask - 1) {
                    const int d = int(xp::ctz64(mask));
                    push(i + DIRS[d], cur_j, out.g[d], st, d, parents[st].last_via, out.h[d]);
                }
            }

            // Through-hole via transitions to every other signal layer nz != iz
            {
                int next_j = cur_j;
                int next_lv = parents[st].last_via;
                bool can_drill = true;
                if (use_jump_state) {
                    next_j = cur_j + 1;
                    if (exact_jumps >= 0 && next_j > exact_jumps) can_drill = false;
                    if (max_jumps >= 0 && next_j > max_jumps) can_drill = false;
                    if (can_drill && min_via_dist2 > 0 && parents[st].last_via >= 0) {
                        int vdx = ix - X(parents[st].last_via);
                        int vdy = iy - Y(parents[st].last_via);
                        if (vdx * vdx + vdy * vdy < min_via_dist2) can_drill = false;
                    }
                    next_lv = i % N;
                }
                if (can_drill) {
                    const CellHot &vc = cells[via_idx(i)];
                    if ((!base_grid[via_idx(i)].owner || base_grid[via_idx(i)].owner == net.id) && !(vc.busy && strict)) {
                        int drill_cost = via_cost;
                        if (soft_jump_cap >= 0 && next_j > soft_jump_cap) {
                            drill_cost += soft_jump_pen;
                        }
                        if (mode_compact && out_soft) {
                            drill_cost += global_out_penalty;
                        }
                        if (mode_corridor) {
                            if (out_soft) drill_cost += max(20, global_out_penalty * 4);
                            if (!base_grid[via_idx(i)].neck) drill_cost += 95;
                        }
                        if (vc.busy) {
                            drill_cost += pressure * 5;
                        }
                        if (!strict) {
                            drill_cost += vc.hist;
                        }
                        for (int nz = 0; nz < NLAYERS; ++nz) {
                            if (nz == iz) continue;
                            int q = idx(ix, iy, nz);
                            int qst = use_jump_state ? (q + next_j * ln) : q;
                            if (astar[qst].seen == -search_id ||
                                (avoid_prefix && self_soft_pen[q] == self_soft_id)) continue;
                            const CellHot &qc = cells[q];
                            if ((base_grid[q].owner && base_grid[q].owner != net.id) || (qc.busy && strict)) continue;
                            push(q, next_j, g + drill_cost, st, 8, next_lv);
                        }
                    }
                }
            }
        }
        return {};
    }

    inline int count_path_vias(const Path &p) {
        int nh = 0;
        for (size_t j = 1; j < p.size(); ++j) {
            if (is_jump(p[j - 1], p[j])) ++nh;
        }
        return nh;
    }

    // A union of corridors alone admits shortcuts across hairpins. Visit
    // the requested disks in order, carrying the via count between legs.
    bool route_guided(Net &s, bool strict) {
        Path trunk{s.pins[0]};
        int cap = s.data() ? max_data_vias : max_acc_vias;
        const bool exact = net_requires_exact_vias(s);
        if (exact) cap = exact_data_vias;
        ++self_soft_id;
        size_t stamped = 0;
        auto extend = [&](int goal, int radius, bool finish, int gate_layer = -1) {
            // Do not permit a new leg to reconnect to a previous turn on
            // the same layer. An overpass remains possible on another layer.
            while (stamped + 4 < trunk.size()) {
                int i = trunk[stamped++];
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        int x = X(i) + dx, y = Y(i) + dy;
                        if (x >= 0 && x < W && y >= 0 && y < H)
                            self_soft_pen[idx(x,y,layer_of(i))] = self_soft_id;
                    }
            }
            int remaining = cap - count_path_vias(trunk);
            auto piece = connect_nodes(s, {trunk.back()}, goal, strict,
                                       finish && exact ? remaining : -1, remaining, nullptr,
                                       min_exact_via_dist2, -1, 0, 40000, false, radius, true, gate_layer);
            if (piece.empty()) return false;
            trunk.insert(trunk.end(), piece.begin()+1, piece.end());
            return true;
        };
        for (size_t j=0; j<s.checkpoints.size(); ++j) {
            const auto& p = s.checkpoints[j];
            const int gate_layer = s.gate_layers.empty() ? -1 : s.gate_layers[j];
            int z = gate_layer >= 0 ? gate_layer : (p.z >= 0 ? p.z : layer_of(trunk.back()));
            int goal = idx(p.x,p.y,z);
            if ((gate_layer < 0 || gate_layer == layer_of(trunk.back())) &&
                dist2_2d(trunk.back(),goal) <= s.guide_radius*s.guide_radius) continue;
            if (!extend(goal,s.guide_radius,false,gate_layer)) return false;
        }
        if (s.pins.size() == 2) {
            if (!extend(s.pins[1],0,true)) return false;
            reverse(trunk.begin(),trunk.end());
            s.paths.push_back(move(trunk));
            return true;
        }
        int remaining = cap - count_path_vias(trunk);
        for (size_t j=1; j<s.pins.size(); ++j) {
            auto branch = connect_nodes(s, {trunk.back()}, s.pins[j], strict, -1,
                                        remaining, nullptr, 0, -1, 0, 90000, false, 0, true);
            if (branch.empty()) return false;
            s.paths.push_back(move(branch));
        }
        reverse(trunk.begin(),trunk.end());
        s.paths.push_back(move(trunk));
        return true;
    }

    bool reroute_net(Net &s, bool strict) {
        if (s.locked) return true;
        auto old = s.paths;
        stamp_net(s, -1);
        s.paths.clear();

        auto route_span_fast_capped = [&](const Path &roots, int goal, int span_cap,
                                          int soft_cap, int soft_pen,
                                          const unordered_map<int, int> *vmap_dram,
                                          bool use_self_soft = false) -> Path {
            // Fast path: 1-layer A* (allows outward-from-U1 `invert` heuristic -> ~10x fewer expansions).
            int fast_exp = post_converge_soft_fwd ? 35000 : -1;
            Path p = connect_nodes(s, roots, goal, strict, -1, -1, nullptr, 0, -1, 0, fast_exp, use_self_soft);
            if (!p.empty()) {
                int pv = count_path_vias(p);
                int base_v = 0;
                if (vmap_dram != nullptr) {
                    int attach = (p.front() == goal) ? p.back() : p.front();
                    auto it = vmap_dram->find(attach);
                    base_v = (it == vmap_dram->end()) ? 0 : it->second;
                }
                if (base_v + pv <= span_cap) {
                    return p;
                }
                // During early negotiated rip-up, keep fast path to avoid 5-layer A* thrashing.
                if (!strict && current_iter < 10) {
                    return p;
                }
            }
            // Exact fallback: bounded-jump A* enforcing hard cap <= span_cap.
            // Cap per-call expansions during heavy non-strict rip-up so congested nets never
            // flood 5 layers for 500ms; strict mode searches exhaustively to guarantee <= span_cap.
            vector<int> init_j;
            const vector<int> *init_ptr = nullptr;
            int eff_cap = span_cap;
            if (vmap_dram != nullptr) {
                init_j.reserve(roots.size());
                int min_rj = INF_COST;
                for (int r : roots) {
                    auto it = vmap_dram->find(r);
                    int rj = (it == vmap_dram->end()) ? 0 : it->second;
                    init_j.push_back(rj);
                    min_rj = min(min_rj, rj);
                }
                if (min_rj == INF_COST) min_rj = 0;
                init_ptr = &init_j;
                eff_cap = max(min_rj, span_cap);
            }
            int cap_exp = post_converge_soft_fwd
                              ? 45000
                              : (exact_data_vias > 0
                                     ? (strict ? -1 : 180000)
                                     : (NLAYERS > 2 ? (strict ? 85000 : 40000) : (strict ? 110000 : 90000)));
            Path p_cap = connect_nodes(
                s, roots, goal, strict, -1, eff_cap, init_ptr, 0, soft_cap, soft_pen, cap_exp, use_self_soft
            );
            if (!p_cap.empty()) return p_cap;
            if (!strict) {
                return p;
            }
            return {};
        };

        bool success = true;
        if (s.escape_vias>=0) {
            auto p = connect_nodes(s, {s.pins[1]}, s.pins[0], strict,
                                   s.escape_vias, s.escape_vias, nullptr, min_exact_via_dist2,
                                   -1, 0, strict ? 30000 : 14000);
            if (p.empty()) success = false;
            else s.paths.push_back(move(p));
        } else if (!s.checkpoints.empty()) {
            success = route_guided(s, strict);
        } else if (s.pins.size() == 2) {
            // Exact-via searches escape outward from the controller.
            bool do_exact = net_requires_exact_vias(s);
            Path p;
            if (do_exact) {
                p = connect_nodes(s, Path{s.pins[0]}, s.pins[1], strict,
                                  exact_data_vias, exact_data_vias, nullptr, min_exact_via_dist2);
                if (!p.empty()) reverse(p.begin(), p.end());
            } else {
                const int cap = s.data() ? max_data_vias : max_acc_vias;
                const bool same_layer = layer_of(s.pins[0]) == layer_of(s.pins[1]);
                // Alternate which end escapes first once congestion persists.
                // Directional bend costs can hide a legal approach to a buried pin.
                const bool forward = cap >= 2 && !strict && current_iter >= 12 && current_iter % 8 < 4;
                const int start = s.pins[forward ? 0 : 1];
                const int end = s.pins[forward ? 1 : 0];
                if (cap < 2 && same_layer) {
                    p = connect_nodes(s, Path{start}, end, strict, -1, 0);
                } else if (cap > 0) {
                    p = connect_nodes(s, Path{start}, end, strict);
                    if (count_path_vias(p) > cap)
                        p = connect_nodes(s, Path{start}, end, strict, -1, cap);
                }
                if (forward) reverse(p.begin(), p.end());
            }
            if (p.empty()) {
                success = false;
            } else {
                s.paths.push_back(move(p));
            }
        } else if ((mode_tree || mode_star || mode_multidrop) && !s.hubs.empty()) {
            // Balanced Steiner tree WITHOUT a single-cell hard hub singularity:
            // 1) Connect adjacent DRAMs (and passive tail at end) with tight <= 1.6 mm tap discipline.
            // 2) Connect U1 (pins[0]) to the DRAM-to-DRAM span nearest the staggered hub s.hubs[0]
            //    (M0 for t_topology, H for star, CK x-zone spine for multidrop), enforcing
            //    hard per-sink path-via cap <= max_acc_vias.
            int last_pin = int(s.pins.size()) - 1;
            vector<Path> dram_span_paths;
            for (int j = last_pin - 1; j >= 1; --j) {
                Path roots{s.pins[j + 1]};
                if (!s.paths.empty()) {
                    const auto &before = s.paths.back();
                    int dist = 0;
                    for (int k = int(before.size()) - 2; k >= 0; --k) {
                        dist += octile(before[k], before[k + 1]);
                        if (dist > 160) break;
                        if (dist2_2d(before[k], s.pins[j + 1]) > 256) break;
                        if (int(roots.size()) >= 48) break;
                        roots.push_back(before[k]);
                    }
                }
                bool is_tail = size_t(j) >= s.receiver_count;
                int span_cap = min(2, max_acc_vias);
                auto path = route_span_fast_capped(
                    roots, s.pins[j], span_cap, is_tail ? 1 : 2, is_tail ? 600 : 1200, nullptr
                );
                if (path.empty() && span_cap < max_acc_vias) {
                    path = route_span_fast_capped(roots, s.pins[j], max_acc_vias, 2, 1200, nullptr);
                }
                if (path.empty()) {
                    success = false;
                    break;
                }
                if (!is_tail) dram_span_paths.push_back(path);
                s.paths.push_back(move(path));
            }
            if (success) {
                // Prefer attaching U1 onto the DRAM-to-DRAM span (not the passive R_VTT tail)
                const vector<Path> &trunk_src = dram_span_paths.empty() ? s.paths : dram_span_paths;
                int h0_x = clamp(s.hubs[0].x, MARGIN, W - MARGIN - 1);
                int h0_y = clamp(s.hubs[0].y, MARGIN, H - MARGIN - 1);
                int h0_ref = idx(h0_x, h0_y, clamp(s.hubs[0].z, 0, NLAYERS - 1));
                Path all_trunk;
                all_trunk.push_back(s.pins[1]);
                for (const auto &pp : trunk_src) {
                    size_t step = max<size_t>(1, pp.size() / 24);
                    for (size_t k = 0; k < pp.size(); k += step) {
                        if (int(all_trunk.size()) >= 96) break;
                        if (find(all_trunk.begin(), all_trunk.end(), pp[k]) == all_trunk.end()) {
                            all_trunk.push_back(pp[k]);
                        }
                    }
                }
                sort(all_trunk.begin(), all_trunk.end(), [&](int a, int b) {
                    return octile(a, h0_ref) < octile(b, h0_ref);
                });
                vector<int> dram_sinks;
                size_t sink_end = s.receiver_end();
                for (size_t j = 1; j < sink_end; ++j) dram_sinks.push_back(s.pins[j]);
                auto vmap_dram = compute_max_vias_to_sinks(s.paths, dram_sinks);
                Path central_roots(all_trunk.begin(), all_trunk.begin() + min<size_t>(32, all_trunk.size()));
                auto u1_path = route_span_fast_capped(
                    central_roots, s.pins[0], max_acc_vias, max(2, max_acc_vias - 1), 600, &vmap_dram
                );
                if (u1_path.empty() && central_roots.size() < all_trunk.size()) {
                    u1_path = route_span_fast_capped(
                        all_trunk, s.pins[0], max_acc_vias, max(2, max_acc_vias - 1), 600, &vmap_dram
                    );
                }
                if (u1_path.empty()) {
                    success = false;
                } else {
                    s.paths.push_back(move(u1_path));
                }
            }
        } else {
            // fly_by / daisy_chain / multidrop (no hubs):
            //   - daisy_chain: dist == 0 (strict pad-to-pad chain)
            //   - fly_by:      dist <= 16 (1.6 mm) tight attachment around DRAM pad/via
            //   - multidrop:   U1 attaches cleanly to spine, DRAMs allow short perpendicular drop taps
            // Enforce hard per-sink path-via cap <= max_acc_vias on ACC nets.
            int last_pin = int(s.pins.size()) - 1;
            vector<int> dram_sinks;
            size_t sink_end = s.receiver_end();
            for (size_t j = 1; j < sink_end; ++j) dram_sinks.push_back(s.pins[j]);

            for (int j = last_pin - 1; j >= 0; --j) {
                Path roots{s.pins[j + 1]};
                if (!mode_daisy && !s.paths.empty()) {
                    const auto &before = s.paths.back();
                    int dist = 0;
                    for (int k = int(before.size()) - 2; k >= 0; --k) {
                        dist += octile(before[k], before[k + 1]);
                        bool allow_long = mode_multidrop && j == 0;
                        if (!allow_long && (dist > 160 || dist2_2d(before[k], s.pins[j + 1]) > 256)) break;
                        if (int(roots.size()) >= 64) break;
                        roots.push_back(before[k]);
                    }
                    if (mode_multidrop && j > 0) {
                        for (const auto &prevp : s.paths) {
                            for (size_t k = 0; k < prevp.size(); k += 4) {
                                if (int(roots.size()) >= 80) break;
                                if (octile(prevp[k], s.pins[j]) <= 220) {
                                    roots.push_back(prevp[k]);
                                }
                            }
                        }
                    }
                }
                Path path;
                bool is_tail = size_t(j) >= s.receiver_count;
                if (j == 0 && !s.paths.empty()) {
                    bool soft_fwd = post_converge_soft_fwd && !mode_multidrop;
                    if (soft_fwd) {
                        ++self_soft_id;
                        int u2_pin = s.pins[1];
                        for (const auto &prev_p : s.paths) {
                            for (int c : prev_p) {
                                if (dist2_2d(c, u2_pin) <= 2025) continue;
                                int cx = X(c), cy = Y(c), cz = layer_of(c);
                                for (int dy = -1; dy <= 1; ++dy) {
                                    for (int dx = -1; dx <= 1; ++dx) {
                                        int nx = cx + dx, ny = cy + dy;
                                        if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                                            int qc = idx(nx, ny, cz);
                                            if (dist2_2d(qc, u2_pin) > 2025) {
                                                self_soft_pen[qc] = self_soft_id;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    auto vmap_dram = compute_max_vias_to_sinks(s.paths, dram_sinks);
                    path = route_span_fast_capped(
                        roots, s.pins[j], max_acc_vias, max(2, max_acc_vias - 1), 500, &vmap_dram, soft_fwd
                    );
                } else {
                    int span_cap = min(2, max_acc_vias);
                    path = route_span_fast_capped(
                        roots, s.pins[j], span_cap, is_tail ? 1 : 2, is_tail ? 600 : 1400, nullptr
                    );
                    if (path.empty() && span_cap < max_acc_vias) {
                        path = route_span_fast_capped(roots, s.pins[j], max_acc_vias, 2, 1400, nullptr);
                    }
                }
                if (path.empty()) {
                    success = false;
                    break;
                }
                s.paths.push_back(move(path));
            }
        }

        if (!success) {
            s.paths = move(old);
        }
        stamp_net(s, 1);
        return success;
    }

    int net_conflicts(Net &s, bool learn) {
        stamp_net(s, -1);
        int n = 0;
        for (const auto &p : s.paths) {
            for (size_t k = 0; k < p.size(); ++k) {
                int i = p[k];
                auto penalize = [&](int q, int scale) {
                    if (!cells[q].busy) return;
                    ++n;
                    if (!learn) return;
                    int bx = X(q), by = Y(q), bz = layer_of(q);
                    for (const auto &off : disk) {
                        if (off.r2 > 16) continue;
                        int qx = bx + off.dx, qy = by + off.dy;
                        if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
                        if (q < LN) {
                            int qi = idx(qx, qy, bz);
                            int weight = off.r2 == 0 ? 34 : (off.r2 <= 2 ? 12 : 3);
                            if (mode_compact && current_iter >= 20) weight *= 5;
                            cells[qi].hist = min(2500, cells[qi].hist + scale * weight);
                            cells[via_idx(qi)].hist = min(2500, cells[via_idx(qi)].hist + 20);
                        } else {
                            cells[LN + qx + W * qy].hist = min(2500, cells[LN + qx + W * qy].hist + 20 * scale);
                        }
                    }
                };
                penalize(i, 1);
                if (k > 0 && is_jump(i, p[k - 1])) {
                    penalize(via_idx(i), 5);
                }
            }
        }
        stamp_net(s, 1);
        return n;
    }

    long score_net(const Net &s) {
        long cost = 0;
        int holes = 0;
        for (const auto &p : s.paths) {
            int prev = -1;
            for (size_t j = 1; j < p.size(); ++j) {
                int a = p[j - 1], b = p[j];
                if (is_jump(a, b)) {
                    ++holes;
                    prev = -1;
                    continue;
                }
                if (prev >= 0 && (a - prev) != (b - a)) {
                    int dot = (X(a) - X(prev)) * (X(b) - X(a)) + (Y(a) - Y(prev)) * (Y(b) - Y(a));
                    cost += (dot > 0) ? 35 : 520;  // strong penalty on 90-deg / acute corners
                }
                cost += octile(a, b);
                cost += base_grid[b].void_pen;
                if (has_global_soft_box && !global_soft_box.contains(X(b), Y(b))) {
                    cost += global_out_penalty;
                }
                if (s.has_corridor) {
                    cost += corridor_penalty_for(s, X(b), Y(b), layer_of(b));
                }
                prev = a;
            }
        }
        if (net_requires_exact_vias(s)) {
            if (holes != exact_data_vias) {
                cost += 500000L * abs(holes - exact_data_vias);
            }
            if (!net_satisfies_exact_via_spacing(s, min_exact_via_dist2)) {
                cost += 500000L;
            }
        }
        if (!s.data() && s.pins.size() >= 3) {
            int pv = compute_net_max_path_vias(s, false);
            if (pv > max_acc_vias) {
                cost += 200000L * (pv - max_acc_vias);
            }
            if (post_converge_soft_fwd && net_has_flyby_backtap_or_wrap(s)) {
                cost += 18000L;
            }
        }
        int cap = s.data() ? max_data_vias : max_acc_vias;
        int over_pen = s.data() ? 2200 : 750;
        return cost + holes * 725 + max(0, holes - cap) * over_pen;
    }

    void save_routes(const string &out_file) {
        ofstream f(out_file);
        if (!f) {
            throw runtime_error("Cannot open output route file: " + out_file);
        }
        for (const auto &s : nets) {
            unordered_set<int> branch_endpoints;
            for (const auto &p : s.paths) {
                if (p.size() >= 2) {
                    branch_endpoints.insert(p.front());
                    branch_endpoints.insert(p.back());
                }
            }
            for (const auto &p : s.paths) {
                if (p.size() < 2) continue;
                f << s.name;
                for (size_t j = 0; j < p.size(); ++j) {
                    if (j > 0 && j + 1 < p.size() &&
                        !branch_endpoints.count(p[j]) &&
                        !is_jump(p[j - 1], p[j]) && !is_jump(p[j], p[j + 1]) &&
                        (p[j] - p[j - 1]) == (p[j + 1] - p[j])) {
                        continue;
                    }
                    f << " " << X(p[j]) << " " << Y(p[j]) << " " << layer_of(p[j]);
                }
                f << "\n";
            }
        }
    }

    bool improve_neighborhood(int k, mt19937 &rng, int round) {
        Net &base = nets[k];
        if (base.locked || base.paths.empty()) return false;
        vector<int> group{k};
        int clashes = net_conflicts(base, false);
        const auto &path = base.paths[rng() % base.paths.size()];
        int focus = path[rng() % path.size()];
        if (clashes) {
            stamp_net(base, -1);
            for (const auto &p : base.paths) {
                for (int q : p) {
                    if (cells[q].busy) focus = q;
                }
            }
            stamp_net(base, 1);
        }

        vector<pair<int, int>> nearby;
        vector<int> direct_clash;
        for (int i = 0; i < int(nets.size()); ++i) {
            if (i == k || nets[i].locked || nets[i].paths.empty()) continue;
            int dmin = INF_COST;
            for (const auto &p : nets[i].paths) {
                for (size_t idx_p = 0; idx_p < p.size(); idx_p += 2) {
                    int q = p[idx_p];
                    dmin = min(dmin, octile(focus, q) + (is_jump(focus, q) ? 40 : 0));
                }
            }
            int reach = clashes ? 220 : (180 + min(60, round * 20));
            if (clashes && dmin <= 45) {
                direct_clash.push_back(i);
            } else if (dmin < reach) {
                nearby.emplace_back(dmin + int(rng() % 48), i);
            }
        }
        sort(nearby.begin(), nearby.end());
        // Always include directly colliding neighbors first when unjamming conflicts
        for (int i : direct_clash) {
            if (int(group.size()) >= 7) break;
            group.push_back(i);
        }
        int take_extra = clashes ? (1 + int(rng() % 5)) : int(rng() % 4);
        int take = min(int(nearby.size()), take_extra);
        for (int i = 0; i < take && int(group.size()) < 8; ++i) {
            group.push_back(nearby[i].second);
        }
        if (round % 3 == 1) {
            shuffle(group.begin(), group.end(), rng);
        }

        long previous = 0;
        for (int q : group) {
            previous += score_net(nets[q]) + 1000000L * net_conflicts(nets[q], false);
        }
        vector<vector<Path>> old;
        old.reserve(group.size());
        for (int q : group) {
            stamp_net(nets[q], -1);
            old.push_back(move(nets[q].paths));
            nets[q].paths.clear();
        }

        bool ok = true;
        long proposed = 0;
        // Adaptive elastic rip-up schedule:
        //   - When conflicts exist: softer spread so bundles deform freely around BGA corners.
        //   - When conflict-free: early rounds pull detours taut; later rounds expand spread
        //     elastically into free open-board channels while preserving bend & via quality.
        via_cost = 500 + int(rng() % 1150);
        if (clashes > 0) {
            spread_cost = 1 + int(rng() % 5);
            bend_cost = 35 + int(rng() % 45);
        } else if (round < 2) {
            spread_cost = 2 + int(rng() % 6);
            bend_cost = 55 + int(rng() % 55);
        } else {
            int base_spread = min(14, 3 + round * 2);
            spread_cost = base_spread + int(rng() % 5);
            bend_cost = 45 + int(rng() % 55);
        }
        for (int q : group) {
            if (!reroute_net(nets[q], true)) {
                ok = false;
                break;
            }
            if (net_requires_exact_vias(nets[q]) &&
                (count_net_vias(nets[q]) != exact_data_vias ||
                 !net_satisfies_exact_via_spacing(nets[q], min_exact_via_dist2))) {
                ok = false;
                break;
            }
            if (!nets[q].data() && nets[q].pins.size() >= 3 &&
                compute_net_max_path_vias(nets[q], false) > max_acc_vias) {
                ok = false;
                break;
            }
            proposed += score_net(nets[q]);
            if (proposed >= previous) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (size_t j = 0; j < group.size(); ++j) {
                Net &s = nets[group[j]];
                stamp_net(s, -1);
                s.paths = move(old[j]);
                stamp_net(s, 1);
            }
        }
        return ok;
    }

    int net_path_octi(const Net &s) {
        int total = 0;
        for (const auto &p : s.paths) {
            for (size_t j = 1; j < p.size(); ++j) {
                if (!is_jump(p[j - 1], p[j])) total += octile(p[j - 1], p[j]);
            }
        }
        return total;
    }

    int path_octi_len(const Path &p) {
        int total = 0;
        for (size_t j = 1; j < p.size(); ++j) {
            if (!is_jump(p[j - 1], p[j])) total += octile(p[j - 1], p[j]);
        }
        return total;
    }

    inline int step_dir_idx(int a, int b) {
        int dx = X(b) - X(a), dy = Y(b) - Y(a);
        if (dx == 1 && dy == 0) return 0;
        if (dx == 1 && dy == 1) return 1;
        if (dx == 0 && dy == 1) return 2;
        if (dx == -1 && dy == 1) return 3;
        if (dx == -1 && dy == 0) return 4;
        if (dx == -1 && dy == -1) return 5;
        if (dx == 0 && dy == -1) return 6;
        if (dx == 1 && dy == -1) return 7;
        return 8;
    }

    inline int dir_diff_45(int d1, int d2) {
        if (d1 == 8 || d2 == 8) return 0;
        int dif = abs(d1 - d2);
        return (dif > 4) ? (8 - dif) : dif;
    }

    Path route_same_layer_octi(const Net &net, int start_node, int goal_node, int z,
                                      bool strict, int max_exp_loc = 18000,
                                      int init_dir = 8, int exit_dir = 8,
                                      int busy_cost = 35,
                                      const unordered_set<int> *forbid_nodes = nullptr) {
        if (start_node == goal_node) return {start_node};
        ++search_id;
        const int base_off = z * N;
        int gx = X(goal_node), gy = Y(goal_node);
        astar[start_node].seen = search_id;
        astar[start_node].dist = 0;
        parents[start_node].set(-1, init_dir, -1);
        // Standard min-heap for exact tiny single-layer A*
        using P = pair<int, int>;
        vector<P> heap;
        heap.reserve(512);
        auto hpush = [&](int f, int u) {
            heap.push_back({f, u});
            push_heap(heap.begin(), heap.end(), greater<P>());
        };
        auto hpop = [&]() -> P {
            pop_heap(heap.begin(), heap.end(), greater<P>());
            P top = heap.back();
            heap.pop_back();
            return top;
        };
        int est0 = octile(start_node, goal_node);
        hpush(est0, start_node);
        int expanded = 0;
        while (!heap.empty()) {
            auto [f, u] = hpop();
            if (astar[u].seen == -search_id) continue;
            astar[u].seen = -search_id;
            if (u == goal_node) {
                Path res;
                for (int cur = u; cur >= 0; cur = parents[cur].prev()) res.push_back(cur);
                reverse(res.begin(), res.end());
                return res;
            }
            if (++expanded > max_exp_loc) return {};
            int ux = X(u), uy = Y(u), udir = parents[u].dir();
            int ug = astar[u].dist;
            for (int d = 0; d < 8; ++d) {
                int dx = (d == 0 || d == 1 || d == 7) ? 1 : ((d == 3 || d == 4 || d == 5) ? -1 : 0);
                int dy = (d == 1 || d == 2 || d == 3) ? 1 : ((d == 5 || d == 6 || d == 7) ? -1 : 0);
                int nx = ux + dx, ny = uy + dy;
                if (nx < MARGIN || nx >= W - MARGIN || ny < MARGIN || ny >= H - MARGIN) continue;
                int q = base_off + ny * W + nx;
                if (astar[q].seen == -search_id) continue;
                if (q == goal_node && exit_dir != 8 && dir_diff_45(d, exit_dir) >= 2) continue;
                if (forbid_nodes && q != goal_node && forbid_nodes->count(q)) continue;
                const CellHot &c = cells[q];
                if ((base_grid[q].owner && base_grid[q].owner != net.id) || (strict && c.busy)) continue;
                int step = (d & 1) ? 14 : 10;
                int turn_pen = 0;
                if (udir != 8 && d != udir) {
                    int dif = dir_diff_45(d, udir);
                    if (dif >= 2) {
                        if (strict || u == start_node) continue;  // enforce >= 135-deg obtuse turns!
                        turn_pen = 450;
                    } else {
                        turn_pen = 6;
                    }
                }
                int busy_pen = (!strict && c.busy) ? busy_cost : 0;
                int soft_pen = c.soft ? 3 : 0;
                int ng = ug + step + turn_pen + busy_pen + soft_pen;
                if (astar[q].seen != search_id || ng < astar[q].dist) {
                    astar[q].seen = search_id;
                    astar[q].dist = ng;
                    parents[q].set(u, d, -1);
                    int dx2 = abs(nx - gx), dy2 = abs(ny - gy);
                    int h = max(dx2, dy2) * 10 + min(dx2, dy2) * 4;
                    hpush(ng + h, q);
                }
            }
        }
        return {};
    }

    void run_length_match_pass(mt19937 &rng) {
        using clk = chrono::steady_clock;
        const auto t_start = clk::now();
        auto elapsed_s = [&]() {
            return chrono::duration<double>(clk::now() - t_start).count();
        };
        // Bound search work independently of CPU load. A proposal finishes
        // atomically before the next budget check, preserving the via caps.
        const long long initial_expansions = explored;
        const long long shorten_limit = initial_expansions + 12000000;
        const long long match_limit = initial_expansions + 75000000;
        int orig_pressure = pressure;
        int orig_spread = spread_cost;
        int orig_bend = bend_cost;
        int orig_via = via_cost;
        bool orig_soft_fwd = post_converge_soft_fwd;
        post_converge_soft_fwd = false;

        int a_cands = 0, a_probe_ok = 0, a_probe_shorter = 0, a_fail_reroute = 0, a_fail_short = 0, a_fail_cap = 0;
        int b_cands = 0, b_spans = 0, b_wps = 0, b_leg_ok = 0, b_self_ok = 0, b_gain_ok = 0, b_fail_reroute = 0, b_fail_cap = 0;
        int b_direct_ok = 0;

        auto collect_lane_stats = [&]() {
            unordered_map<int, pair<int, int>> lmm;  // lane_id -> (min, max)
            vector<int> acc_lens;
            for (const auto &s : nets) {
                if (s.locked || s.paths.empty()) continue;
                int l = net_path_octi(s);
                if (s.lane_id >= 0) {
                    auto it = lmm.find(s.lane_id);
                    if (it == lmm.end()) lmm[s.lane_id] = {l, l};
                    else { it->second.first = min(it->second.first, l); it->second.second = max(it->second.second, l); }
                } else if (!s.data() && s.pins.size() >= 3) {
                    acc_lens.push_back(l);
                }
            }
            return pair<unordered_map<int, pair<int, int>>, vector<int>>{move(lmm), move(acc_lens)};
        };

        auto valid_net_after = [&](Net &s) -> bool {
            if (s.paths.empty() || net_conflicts(s, false) > 0) return false;
            if (net_requires_exact_vias(s) &&
                (count_net_vias(s) != exact_data_vias ||
                 !net_satisfies_exact_via_spacing(s, min_exact_via_dist2))) return false;
            if (!s.data() && s.pins.size() >= 3 && compute_net_max_path_vias(s, false) > max_acc_vias) return false;
            return true;
        };

        // Coarse XY bins include the layer and through-via flag of each
        // occupied grid point. Only committed edits invalidate this index.
        constexpr int tile = 8;
        const int cols = (W + tile - 1) / tile;
        struct Occupant { int net, x, y, z; bool hole; };
        vector<vector<Occupant>> bins(cols * ((H + tile - 1) / tile));
        bool dirty = true;
        auto rebuild = [&]() {
            for (auto &bin : bins) bin.clear();
            for (int j = 0; j < int(nets.size()); ++j) {
                if (nets[j].locked) continue;
                for (const auto &p : nets[j].paths) {
                    for (size_t i = 0; i < p.size(); ++i) {
                        int u = p[i], x = X(u), y = Y(u);
                        bins[(y / tile) * cols + x / tile].push_back(
                            {j, x, y, layer_of(u), i > 0 && is_jump(p[i-1], u)});
                    }
                }
            }
            dirty = false;
        };
        auto collect_blockers_along = [&](int skip_idx, const vector<Path> &probe_paths, int max_b = 8) {
            if (dirty) rebuild();
            vector<unsigned char> seen(nets.size(), 0);
            seen[skip_idx] = 1;
            vector<int> out;
            const int rad2_trace = max(16, open_r2 + 6);
            const int rad2_hole = max(14, open_r2 + 6);
            const int reach = max(5, int(ceil(sqrt(double(rad2_trace)))));
            for (const auto &p : probe_paths) {
                for (size_t pi = 0; pi < p.size(); ++pi) {
                    int u = p[pi];
                    bool hole = pi > 0 && is_jump(p[pi - 1], u);
                    if (!cells[u].busy && !(hole && cells[via_idx(u)].busy)) continue;
                    int x = X(u), y = Y(u), z = layer_of(u);
                    const size_t first = out.size();
                    for (int by = max(0, y-reach)/tile; by <= min(H-1, y+reach)/tile; ++by) {
                        for (int bx = max(0, x-reach)/tile; bx <= min(W-1, x+reach)/tile; ++bx) {
                            for (const Occupant &v : bins[by * cols + bx]) {
                                if (seen[v.net]) continue;
                                int dx = v.x - x, dy = v.y - y;
                                int d2 = dx * dx + dy * dy;
                                if ((hole && v.hole && d2 < 25) ||
                                    ((hole || v.hole) && d2 < rad2_hole) ||
                                    (v.z == z && d2 < rad2_trace)) {
                                    seen[v.net] = 1;
                                    out.push_back(v.net);
                                }
                            }
                        }
                    }
                    // Preserve the previous net-order tie break at each sample.
                    sort(out.begin() + first, out.end());
                    if (int(out.size()) >= max_b) {
                        out.resize(max_b);
                        return out;
                    }
                }
            }
            return out;
        };
        rebuild();

        // Sub-pass A: Direct-Chord Outlier Shortening
        // Note: octile() scale is 100 units per 1.00 mm (1 grid cell = 0.10 mm = 10 octile units).
        int shortened_cnt = 0;
        for (int rnd = 0; rnd < 3 && explored < shorten_limit; ++rnd) {
            auto [lmm, acc_lens] = collect_lane_stats();
            int acc_med = 0;
            if (!acc_lens.empty()) {
                nth_element(acc_lens.begin(), acc_lens.begin() + acc_lens.size() / 2, acc_lens.end());
                acc_med = acc_lens[acc_lens.size() / 2];
            }
            vector<pair<int, int>> cands;
            for (size_t i = 0; i < nets.size(); ++i) {
                const Net &s = nets[i];
                if (s.locked || s.paths.empty()) continue;
                int l = net_path_octi(s);
                if (s.lane_id >= 0) {
                    auto [mn, mx] = lmm[s.lane_id];
                    int dqs_l = lane_dqs_octi.count(s.lane_id) ? lane_dqs_octi.at(s.lane_id) : mn;
                    int ref_l = min(mn, dqs_l);
                    if (l > ref_l + 160) cands.push_back({l - ref_l, int(i)});
                } else if (!s.data() && s.pins.size() >= 3 && acc_med > 0 && l > acc_med + 800) {
                    cands.push_back({l - acc_med, int(i)});
                }
            }
            sort(cands.begin(), cands.end(), greater<pair<int, int>>());
            int rnd_ok = 0;
            for (auto [exc, si] : cands) {
                if (explored >= shorten_limit) break;
                ++a_cands;
                Net &s = nets[si];
                int old_l = net_path_octi(s);
                int lane_cap = INF_COST;
                if (s.lane_id >= 0) {
                    int dqs_l = lane_dqs_octi.count(s.lane_id) ? lane_dqs_octi.at(s.lane_id) : 0;
                    lane_cap = max(lmm[s.lane_id].second, dqs_l + 40);
                }
                // Fast 0-blocker strict shorten check first!
                {
                    vector<Path> saved_s0 = s.paths;
                    stamp_net(s, -1);
                    s.paths.clear();
                    pressure = orig_pressure;
                    spread_cost = 1;
                    bend_cost = 40;
                    via_cost = orig_via;
                    if (reroute_net(s, true) && valid_net_after(s) && net_path_octi(s) <= old_l - 80 &&
                        (s.lane_id < 0 || net_path_octi(s) <= lane_cap)) {
                        dirty = true;
                        ++shortened_cnt;
                        ++rnd_ok;
                        if (s.lane_id >= 0) {
                            lmm[s.lane_id].second = max(lmm[s.lane_id].first, net_path_octi(s));
                        }
                        continue;
                    }
                    stamp_net(s, -1);
                    s.paths = saved_s0;
                    stamp_net(s, 1);
                }
                // Probe low-pressure non-strict route
                vector<Path> saved_s = s.paths;
                stamp_net(s, -1);
                s.paths.clear();
                pressure = 18;
                spread_cost = 1;
                bend_cost = 35;
                via_cost = max(250, orig_via / 2);
                bool probe_ok = reroute_net(s, false);
                vector<Path> probe_paths = s.paths;
                int probe_l = probe_ok ? net_path_octi(s) : INF_COST;
                // CRITICAL: unstamp probe_paths before restoring saved_s or ghost busy cells leak!
                stamp_net(s, -1);
                s.paths = saved_s;
                stamp_net(s, 1);
                if (!probe_ok) continue;
                ++a_probe_ok;
                if (probe_l > old_l - 80) continue;
                ++a_probe_shorter;

                bool is_extreme_acc = (!s.data() && s.pins.size() >= 3 && acc_med > 0 && old_l > acc_med + 1600);
                vector<int> blockers = collect_blockers_along(si, probe_paths, is_extreme_acc ? 14 : 8);
                vector<int> base_group;
                base_group.push_back(si);
                for (int bi : blockers) base_group.push_back(bi);

                bool committed_a = false;
                int max_ord = is_extreme_acc ? 3 : 2;
                for (int ord = 0; ord < max_ord && !committed_a; ++ord) {
                    vector<int> group = base_group;
                    if (ord >= 1) {
                        if (blockers.empty()) break;
                        if (is_extreme_acc) {
                            shuffle(group.begin() + 1, group.end(), rng);
                        } else {
                            rotate(group.begin() + 1, group.begin() + 1 + (rnd + 1) % blockers.size(), group.end());
                        }
                    }
                    vector<vector<Path>> old_paths;
                    old_paths.reserve(group.size());
                    for (int gi : group) {
                        stamp_net(nets[gi], -1);
                        old_paths.push_back(move(nets[gi].paths));
                        nets[gi].paths.clear();
                    }
                    bool ok = true;
                    int fail_reason = 0;
                    pressure = orig_pressure;
                    spread_cost = 1;
                    bend_cost = 40;
                    via_cost = orig_via;
                    for (size_t k = 0; k < group.size(); ++k) {
                        Net &gn = nets[group[k]];
                        if (!reroute_net(gn, true) || !valid_net_after(gn)) { ok = false; fail_reason = 1; break; }
                        if (k == 0 && net_path_octi(gn) > old_l - 80) { ok = false; fail_reason = 2; break; }
                        if (gn.lane_id >= 0) {
                            int dqs_g = lane_dqs_octi.count(gn.lane_id) ? lane_dqs_octi.at(gn.lane_id) : 0;
                            int cap_g = (k == 0 && gn.lane_id == s.lane_id)
                                ? lane_cap
                                : max(lmm[gn.lane_id].second, dqs_g + 100);
                            if (net_path_octi(gn) > cap_g) { ok = false; fail_reason = 3; break; }
                        }
                    }
                    if (!ok) {
                        for (size_t k = 0; k < group.size(); ++k) {
                            Net &gn = nets[group[k]];
                            stamp_net(gn, -1);
                            gn.paths = move(old_paths[k]);
                            stamp_net(gn, 1);
                        }
                        if (ord == 0) {
                            if (fail_reason == 1) ++a_fail_reroute;
                            else if (fail_reason == 2) ++a_fail_short;
                            else if (fail_reason == 3) ++a_fail_cap;
                        }
                    } else {
                        dirty = true;
                        ++shortened_cnt;
                        ++rnd_ok;
                        committed_a = true;
                        if (s.lane_id >= 0) {
                            lmm[s.lane_id].second = max(lmm[s.lane_id].first, net_path_octi(s));
                        }
                    }
                }
            }
            if (rnd_ok == 0) break;
        }

        // Sub-pass B: Atomic Single-Layer Trapezoid Detour for Short Byte-Lane Nets
        // Phase 0: standard trapezoid flat (off/3); Phase 1: narrow U-lobe (off/6) + wider offsets (up to 9.2mm).
        int elongated_cnt = 0;
        const int self_d2_min = max(7, open_r2);
        for (int phase = 0; phase < 2 && explored < match_limit; ++phase) {
        for (int rnd = 0; rnd < 24 && explored < match_limit; ++rnd) {
            auto [lmm, _al] = collect_lane_stats();
            unordered_map<int, int> lane_T;
            for (const auto &[lid, mm] : lmm) {
                int dqs_l = lane_dqs_octi.count(lid) ? lane_dqs_octi.at(lid) : 0;
                lane_T[lid] = max(dqs_l, mm.second);
            }
            bool any_rnd = false;
            vector<pair<int, int>> short_list;
            for (size_t i = 0; i < nets.size(); ++i) {
                const Net &s = nets[i];
                if (s.locked || s.lane_id < 0 || s.paths.empty()) continue;
                int T = lane_T[s.lane_id];
                int l = net_path_octi(s);
                if (l < T - 80) short_list.push_back({T - l, int(i)});
            }
            sort(short_list.begin(), short_list.end(), greater<pair<int, int>>());
            if (short_list.empty()) break;

            for (auto [deficit, si] : short_list) {
                if (explored >= match_limit) break;
                ++b_cands;
                Net &s = nets[si];
                if (s.paths.size() != 1) continue;
                // A tentative detour clears s.paths and invalidates references.
                const Path p = s.paths[0];
                if (p.size() < 12) continue;
                if (dirty) rebuild();
                int max_gain = min(deficit, 800);

                // Collect non-neck same-layer segment spans [ia, ib] (1.2..7.5 mm) evenly distributed along p
                vector<pair<int, int>> all_spans;
                for (size_t ia = 2; ia + 10 < p.size(); ia += 3) {
                    if (base_grid[p[ia]].neck || is_jump(p[ia - 1], p[ia])) continue;
                    int z = layer_of(p[ia]);
                    int acc_l = 0;
                    for (size_t ib = ia + 1; ib < p.size() - 2; ++ib) {
                        if (is_jump(p[ib - 1], p[ib]) || layer_of(p[ib]) != z || base_grid[p[ib]].neck) break;
                        acc_l += octile(p[ib - 1], p[ib]);
                        if (acc_l >= 120 && acc_l <= 750) {
                            all_spans.push_back({int(ia), int(ib)});
                            break;
                        }
                        if (acc_l > 750) break;
                    }
                }
                if (all_spans.empty()) continue;
                vector<pair<int, int>> span_cands;
                size_t step_sp = max<size_t>(1, all_spans.size() / 12);
                for (size_t idx_s = 0; idx_s < all_spans.size() && span_cands.size() < 12; idx_s += step_sp) {
                    span_cands.push_back(all_spans[idx_s]);
                }

                bool committed = false;
                for (auto [ia, ib] : span_cands) {
                    if (explored >= match_limit || committed) break;
                    ++b_spans;
                    int a = p[ia], b = p[ib];
                    int z = layer_of(a);
                    int in_dir = step_dir_idx(p[ia - 1], p[ia]);
                    int out_dir = step_dir_idx(p[ib], p[ib + 1]);
                    int base_span = 0;
                    for (int k = ia; k < ib; ++k) base_span += octile(p[k], p[k + 1]);
                    double mx = 0.5 * (X(a) + X(b)), my = 0.5 * (Y(a) + Y(b));
                    double dx = double(X(b) - X(a)), dy = double(Y(b) - Y(a));
                    double dl = max(1.0, hypot(dx, dy));
                    double nx = -dy / dl, ny = dx / dl;

                    struct TrapCand { int score, w1x, w1y, w2x, w2y, fdir, est_gain; };
                    // Pick nearest 8-way octilinear direction for the trapezoid top flat W1 -> W2
                    int d_flat = 0;
                    double best_dot = -1e9;
                    for (int d = 0; d < 8; ++d) {
                        int fdx = (d == 0 || d == 1 || d == 7) ? 1 : ((d == 3 || d == 4 || d == 5) ? -1 : 0);
                        int fdy = (d == 1 || d == 2 || d == 3) ? 1 : ((d == 5 || d == 6 || d == 7) ? -1 : 0);
                        double fl = hypot(double(fdx), double(fdy));
                        double dt = (dx * fdx + dy * fdy) / (dl * fl);
                        if (dt > best_dot) { best_dot = dt; d_flat = d; }
                    }
                    int fdx = (d_flat == 0 || d_flat == 1 || d_flat == 7) ? 1 : ((d_flat == 3 || d_flat == 4 || d_flat == 5) ? -1 : 0);
                    int fdy = (d_flat == 1 || d_flat == 2 || d_flat == 3) ? 1 : ((d_flat == 5 || d_flat == 6 || d_flat == 7) ? -1 : 0);
                    double fl = hypot(double(fdx), double(fdy));
                    int mx_i = int(lround(mx)), my_i = int(lround(my));
                    vector<TrapCand> wps;
                    for (int sgn : {1, -1}) {
                        static const int offs_p0[] = {8, 12, 16, 22, 28, 36, 46, 56, 68};
                        static const int offs_p1[] = {8, 14, 22, 32, 44, 58, 74, 90};
                        const int *offs = (phase == 0) ? offs_p0 : offs_p1;
                        const int n_offs = (phase == 0) ? 9 : 8;
                        for (int oi = 0; oi < n_offs; ++oi) {
                            int off = offs[oi];
                            int off_step = max(2, int(lround(double(off) / fl)));
                            int raw_fh = (phase == 0) ? max(4, off / 3) : max(3, off / 6);
                            int fhalf = max(2, int(lround(double(raw_fh) / fl)));
                            int w1x = mx_i - fhalf * fdx + sgn * off_step * (-fdy);
                            int w1y = my_i - fhalf * fdy + sgn * off_step * fdx;
                            int w2x = mx_i + fhalf * fdx + sgn * off_step * (-fdy);
                            int w2y = my_i + fhalf * fdy + sgn * off_step * fdx;
                            if (w1x < MARGIN + 1 || w1x >= W - MARGIN - 1 || w1y < MARGIN + 1 || w1y >= H - MARGIN - 1) continue;
                            if (w2x < MARGIN + 1 || w2x >= W - MARGIN - 1 || w2y < MARGIN + 1 || w2y >= H - MARGIN - 1) continue;
                            // Verify straight flat W1 -> W2 is owner-free and non-neck
                            bool flat_ok = true;
                            int flat_busy = 0, flat_soft = 0;
                            int nsteps = 2 * fhalf;
                            for (int st = 0; st <= nsteps; ++st) {
                                int fx = w1x + st * fdx, fy = w1y + st * fdy;
                                int fu = idx(fx, fy, z);
                                if (base_grid[fu].neck || (base_grid[fu].owner && base_grid[fu].owner != s.id)) {
                                    flat_ok = false;
                                    break;
                                }
                                if (cells[fu].busy) ++flat_busy;
                                flat_soft += cells[fu].soft;
                            }
                            if (!flat_ok) continue;
                            int wu1 = idx(w1x, w1y, z), wu2 = idx(w2x, w2y, z);
                            int est = octile(a, wu1) + octile(wu1, wu2) + octile(wu2, b) - base_span;
                            if (est < 80 || est > max_gain) continue;
                            int sc = flat_busy * 6 + flat_soft / max(1, nsteps + 1) + abs(est - min(deficit, 360)) / 50;
                            wps.push_back({sc, w1x, w1y, w2x, w2y, d_flat, est});
                        }
                    }
                    sort(wps.begin(), wps.end(), [](const TrapCand &u, const TrapCand &v) { return u.score < v.score; });
                    int tried_wp = 0;
                    for (const auto &wp : wps) {
                        if (tried_wp++ >= 5 || explored >= match_limit) break;
                        ++b_wps;
                        int wu1 = idx(wp.w1x, wp.w1y, z);
                        int wu2 = idx(wp.w2x, wp.w2y, z);
                        int tdx = (wp.fdir == 0 || wp.fdir == 1 || wp.fdir == 7) ? 1 : ((wp.fdir == 3 || wp.fdir == 4 || wp.fdir == 5) ? -1 : 0);
                        int tdy = (wp.fdir == 1 || wp.fdir == 2 || wp.fdir == 3) ? 1 : ((wp.fdir == 5 || wp.fdir == 6 || wp.fdir == 7) ? -1 : 0);
                        int nsteps = max(abs(wp.w2x - wp.w1x), abs(wp.w2y - wp.w1y));
                        const Path &old_p = p;
                        // Keep untouched prefix/suffix as forbidden so detour legs never cross own net
                        unordered_set<int> forbid;
                        for (int k = 0; k < ia - 1; ++k) {
                            if (layer_of(old_p[k]) == z) forbid.insert(old_p[k]);
                        }
                        for (int k = ib + 2; k < int(old_p.size()); ++k) {
                            if (layer_of(old_p[k]) == z) forbid.insert(old_p[k]);
                        }
                        Path leg_top;
                        leg_top.reserve(nsteps + 1);
                        bool top_clear_forbid = true;
                        for (int st = 0; st <= nsteps; ++st) {
                            int fu = idx(wp.w1x + st * tdx, wp.w1y + st * tdy, z);
                            if (forbid.count(fu)) { top_clear_forbid = false; break; }
                            leg_top.push_back(fu);
                        }
                        if (!top_clear_forbid || leg_top.size() < 2) continue;
                        stamp_net(s, -1);
                        s.paths.clear();
                        // Route trapezoid: a -> W1 (exit along d_flat), straight W1 -> W2, W2 -> b (init along d_flat)
                        bool leg_strict_ok = false;
                        Path leg1 = route_same_layer_octi(s, a, wu1, z, true, 6000, in_dir, wp.fdir, 25, &forbid);
                        Path leg2 = leg1.empty() ? Path{} : route_same_layer_octi(
                            s, wu2, b, z, true, 6000, wp.fdir, out_dir, 25, &forbid);
                        bool top_strict_ok = true;
                        for (int fu : leg_top) {
                            if (cells[fu].busy) { top_strict_ok = false; break; }
                        }
                        if (!leg1.empty() && !leg2.empty() && top_strict_ok) {
                            leg_strict_ok = true;
                        } else {
                            leg1 = route_same_layer_octi(s, a, wu1, z, false, 8000, in_dir, wp.fdir, 25, &forbid);
                            leg2 = leg1.empty() ? Path{} : route_same_layer_octi(
                                s, wu2, b, z, false, 8000, wp.fdir, out_dir, 25, &forbid);
                        }
                        if (leg1.empty() || leg2.empty()) {
                            s.paths = {old_p};
                            stamp_net(s, 1);
                            continue;
                        }
                        ++b_leg_ok;
                        Path new_p;
                        new_p.insert(new_p.end(), old_p.begin(), old_p.begin() + ia);
                        new_p.insert(new_p.end(), leg1.begin(), leg1.end());
                        new_p.insert(new_p.end(), leg_top.begin() + 1, leg_top.end());
                        new_p.insert(new_p.end(), leg2.begin() + 1, leg2.end());
                        new_p.insert(new_p.end(), old_p.begin() + ib + 1, old_p.end());
                        int ins_len = int(leg1.size()) + int(leg_top.size()) - 1 + int(leg2.size()) - 1;
                        int ins_lo = max(1, ia - 1);
                        int ins_hi = min<int>(int(new_p.size()) - 2, ia + ins_len);
                        // Check >= 135-deg obtuse turns ONLY on inserted splice + junction vertices
                        bool self_ok = true;
                        for (int u = ins_lo; u <= ins_hi; ++u) {
                            if (is_jump(new_p[u - 1], new_p[u]) || is_jump(new_p[u], new_p[u + 1])) continue;
                            int dot = (X(new_p[u]) - X(new_p[u - 1])) * (X(new_p[u + 1]) - X(new_p[u])) +
                                      (Y(new_p[u]) - Y(new_p[u - 1])) * (Y(new_p[u + 1]) - Y(new_p[u]));
                            if (dot <= 0) { self_ok = false; break; }
                        }
                        // Check self-clearance involving newly inserted nodes only
                        if (self_ok) {
                            int nlo = max(0, ia);
                            int nhi = min<int>(int(new_p.size()) - 1, ia + ins_len - 1);
                            for (int u = nlo; u <= nhi && self_ok; ++u) {
                                int zu = layer_of(new_p[u]);
                                int ux = X(new_p[u]), uy = Y(new_p[u]);
                                for (int v = 0; v < int(new_p.size()); ++v) {
                                    if (abs(v - u) < 6) continue;
                                    if (layer_of(new_p[v]) != zu) continue;
                                    int ddx = X(new_p[v]) - ux, ddy = Y(new_p[v]) - uy;
                                    if (ddx * ddx + ddy * ddy < self_d2_min) { self_ok = false; break; }
                                }
                            }
                        }
                        if (!self_ok) {
                            s.paths = {old_p};
                            stamp_net(s, 1);
                            continue;
                        }
                        ++b_self_ok;
                        int gain = path_octi_len(new_p) - path_octi_len(old_p);
                        if (gain < 80 || gain > max_gain) {
                            s.paths = {old_p};
                            stamp_net(s, 1);
                            continue;
                        }
                        ++b_gain_ok;
                        if (leg_strict_ok) {
                            s.paths = {new_p};
                            stamp_net(s, 1);
                            if (valid_net_after(s)) {
                                dirty = true;
                                ++elongated_cnt;
                                ++b_direct_ok;
                                any_rnd = true;
                                committed = true;
                                break;
                            }
                            stamp_net(s, -1);
                            s.paths = {old_p};
                            stamp_net(s, 1);
                            continue;
                        }
                        vector<int> blockers = collect_blockers_along(si, {new_p}, 8);
                        if (blockers.empty()) {
                            s.paths = {new_p};
                            stamp_net(s, 1);
                            if (valid_net_after(s)) {
                                dirty = true;
                                ++elongated_cnt;
                                ++b_direct_ok;
                                any_rnd = true;
                                committed = true;
                                break;
                            }
                            stamp_net(s, -1);
                            s.paths = {old_p};
                            stamp_net(s, 1);
                            continue;
                        }
                        vector<vector<Path>> old_b;
                        vector<int> old_b_len;
                        old_b.reserve(blockers.size());
                        old_b_len.reserve(blockers.size());
                        for (int bi : blockers) {
                            old_b_len.push_back(net_path_octi(nets[bi]));
                            stamp_net(nets[bi], -1);
                            old_b.push_back(move(nets[bi].paths));
                            nets[bi].paths.clear();
                        }
                        bool ok = false;
                        int b_fail = 1;
                        for (int bord = 0; bord < 2 && !ok; ++bord) {
                            if (bord == 1 && blockers.size() < 2) break;
                            vector<int> b_order(blockers.size());
                            iota(b_order.begin(), b_order.end(), 0);
                            if (bord == 1) reverse(b_order.begin(), b_order.end());
                            s.paths = {new_p};
                            stamp_net(s, 1);
                            ok = valid_net_after(s);
                            b_fail = ok ? 0 : 1;
                            pressure = orig_pressure;
                            spread_cost = 1;
                            bend_cost = 40;
                            via_cost = orig_via;
                            int net_deficit_delta = gain;
                            vector<int> placed_k;
                            for (size_t idx_k = 0; ok && idx_k < b_order.size(); ++idx_k) {
                                int k = b_order[idx_k];
                                Net &bn = nets[blockers[k]];
                                if (!reroute_net(bn, true)) { ok = false; b_fail = 1; break; }
                                placed_k.push_back(k);
                                if (!valid_net_after(bn)) { ok = false; b_fail = 1; break; }
                                int new_bl = net_path_octi(bn);
                                if (bn.lane_id >= 0) {
                                    // Strictly zero ceiling creep: blocker cannot exceed lane_T (or its prior length).
                                    int bn_cap = max(lane_T[bn.lane_id], old_b_len[k]);
                                    if (new_bl > bn_cap) { ok = false; b_fail = 2; break; }
                                    if (new_bl < old_b_len[k]) net_deficit_delta -= (old_b_len[k] - new_bl);
                                } else if (!bn.data() && bn.pins.size() >= 3) {
                                    // Never let an ACC blocker balloon past max(old + 1.5mm, 72mm)
                                    if (new_bl > max(old_b_len[k] + 150, 7200)) { ok = false; b_fail = 2; break; }
                                }
                            }
                            // Strictly reduce total byte-lane deficit across {s} U blockers (zero ping-pong!)
                            if (ok && net_deficit_delta < 40) { ok = false; b_fail = 2; }
                            if (!ok) {
                                for (int pk : placed_k) {
                                    Net &bn = nets[blockers[pk]];
                                    stamp_net(bn, -1);
                                    bn.paths.clear();
                                }
                                stamp_net(s, -1);
                                s.paths.clear();
                            }
                        }
                        if (!ok) {
                            if (b_fail == 1) ++b_fail_reroute;
                            else if (b_fail == 2) ++b_fail_cap;
                            for (size_t k = 0; k < blockers.size(); ++k) {
                                Net &bn = nets[blockers[k]];
                                bn.paths = move(old_b[k]);
                                stamp_net(bn, 1);
                            }
                            s.paths = {old_p};
                            stamp_net(s, 1);
                        } else {
                            dirty = true;
                            ++elongated_cnt;
                            any_rnd = true;
                            committed = true;
                            break;
                        }
                    }
                }
            }
            if (!any_rnd) break;
        }
        }

        pressure = orig_pressure;
        spread_cost = orig_spread;
        bend_cost = orig_bend;
        via_cost = orig_via;
        post_converge_soft_fwd = orig_soft_fwd;
        log << "length_match shortened=" << shortened_cnt << " elongated=" << elongated_cnt
             << " (a: c=" << a_cands << " po=" << a_probe_ok << " ps=" << a_probe_shorter
             << " fr=" << a_fail_reroute << " fs=" << a_fail_short << " fc=" << a_fail_cap
             << " | b: c=" << b_cands << " sp=" << b_spans << " wp=" << b_wps
             << " lo=" << b_leg_ok << " so=" << b_self_ok << " go=" << b_gain_ok
             << " dir=" << b_direct_ok << " fr=" << b_fail_reroute << " fc=" << b_fail_cap
             << ") expansions=" << explored - initial_expansions << " t=" << elapsed_s() << "s" << endl;
    }

    int run_refine(const string &out_file, const string &seed_file,
                          mt19937 &rng, int rounds, vector<int> &order) {
        post_converge_soft_fwd = true;
        load_routes(seed_file, false);
        for (int iter = 0; iter < rounds; ++iter) {
            int changed = 0, holes = 0, errors = 0;
            shuffle(order.begin(), order.end(), rng);
            for (int k : order) {
                Net &s = nets[k];
                if (s.locked) continue;
                if (iter > 1 && !net_conflicts(s, false) && s.data() && score_net(s) < 4300 && (rng() % 4)) {
                    continue;
                }
                changed += improve_neighborhood(k, rng, iter);
            }
            for (auto &s : nets) {
                if (!s.locked) errors += net_conflicts(s, false);
                for (const auto &p : s.paths) {
                    for (size_t j = 1; j < p.size(); ++j) {
                        holes += is_jump(p[j], p[j - 1]);
                    }
                }
            }
            log << "refine " << iter << " changed=" << changed
                 << " vias=" << holes << " errors=" << errors << endl;
            save_routes(out_file);
        }
        for (auto &s : nets) {
            if (!s.locked && net_conflicts(s, false)) return 1;
        }
        return 0;
    }

    int solve(int seed, int max_iters, int target_via, int sep, int refine_rounds,
              atomic<bool> &solved) {
        mt19937 rng(seed);
        vector<int> order(nets.size());
        iota(order.begin(), order.end(), 0);

        int clean = 0;
        int clean_zero_conf = 0;
        bool routed_ok = false;
        vector<Net> best_nets;
        for (int iter = 0; iter < max_iters; ++iter) {
            if (solved.load(memory_order_relaxed)) return 1;
            current_iter = iter;
            explored = 0;
            bool strict = clean > 0;
            pressure = min(2000, 14 + iter * 6 + max(0, iter - 20) * 36);
            if (mode_corridor && iter % 4 == 3 && !strict) {
                for (auto &c : cells) c.hist = (c.hist * 7) / 8;
            }
            if (mode_compact && !strict && iter % 9 == 8) {
                for (auto &c : cells) c.hist = (c.hist * 3) / 4;
            }
            if (iter > 40 && iter % 25 == 0 && !strict) {
                for (auto &c : cells) c.hist = (c.hist * 2) / 3;
                pressure = mode_corridor ? max(290, pressure / 2) : max(240, pressure / 2);
            }
            via_cost = strict ? max(840, target_via * 2) : target_via;
            if (mode_compact && !strict && exact_data_vias <= 0) {
                via_cost = (iter > 18 ? target_via : max(120, target_via / 2));
            }
            // Reopen congested escape channels periodically once the initial
            // negotiation has settled. Hard clearance and via checks are unchanged.
            if (mode_compact && !strict && iter >= 20 && iter % 12 <= 4) {
                via_cost = min(via_cost, 115);
            }
            spread_cost = strict ? sep : min(3, sep);
            bend_cost = strict ? 68 : 22;

            shuffle(order.begin(), order.end(), rng);
            for (int k : order) {
                Net &s = nets[k];
                if (s.locked) continue;
                if (!strict && iter > 8 && (iter % 8) && (iter % 25) &&
                    !s.paths.empty() && net_conflicts(s, false) == 0) {
                    continue;
                }
                if (!reroute_net(s, strict) && s.paths.empty()) {
                    // Allow retry on next iteration instead of failing prematurely on tight boards
                    if (iter > 5) {
                        log << "WARN cannot route " << s.name << " at iter " << iter << endl;
                    }
                }
            }

            int nc = 0, total = 0, holes = 0, missing = 0, bad_data_v = 0, max_acc_pv = 0, over_acc_pv = 0;
            for (auto &s : nets) {
                if (s.paths.empty()) {
                    ++missing;
                    ++nc;
                    continue;
                }
                int c = s.locked ? 0 : net_conflicts(s, true);
                if (c > 0) ++nc;
                total += c;
                int nh = 0;
                for (const auto &p : s.paths) {
                    for (size_t j = 1; j < p.size(); ++j) {
                        nh += is_jump(p[j], p[j - 1]);
                    }
                }
                holes += nh;
                if (net_requires_exact_vias(s) && nh != exact_data_vias) ++bad_data_v;
                if (!s.locked && !s.data() && s.pins.size() >= 3) {
                    int pv = compute_net_max_path_vias(s, false);
                    max_acc_pv = max(max_acc_pv, pv);
                    if (pv > max_acc_vias) ++over_acc_pv;
                }
            }
            log << "iter " << iter << " nets=" << nc << " missing=" << missing
                 << " conflict=" << total << " vias=" << holes
                 << " bad_dv=" << bad_data_v << " max_acc_pv=" << max_acc_pv
                 << " expansions=" << explored << endl;
            last_nc = nc;
            array<int, 5> score = {missing, total, bad_data_v, over_acc_pv, holes};
            if (score < best_score) {
                best_score = score;
                best_nets = nets;
            }
            if (!nc && !missing && !bad_data_v) {
                ++clean_zero_conf;
            } else {
                clean_zero_conf = 0;
            }
            const int max_pv_att = (exact_data_vias > 0) ? 18 : 6;
            if (!nc && !missing && !bad_data_v && over_acc_pv > 0 &&
                (exact_data_vias > 0 || clean_zero_conf <= 2)) {
                // Immediately tighten any over-cap ACC nets (single-net strict first, then atomic neighborhood rip-up)
                int fixed_pv = 0;
                for (int k : order) {
                    Net &s = nets[k];
                    if (!s.locked && !s.data() && s.pins.size() >= 3 &&
                        compute_net_max_path_vias(s, false) > max_acc_vias) {
                        if (reroute_net(s, true) &&
                            compute_net_max_path_vias(s, false) <= max_acc_vias) {
                            ++fixed_pv;
                            continue;
                        }
                        for (int att = 0; att < max_pv_att; ++att) {
                            improve_neighborhood(k, rng, iter + att);
                            if (compute_net_max_path_vias(s, false) <= max_acc_vias) {
                                ++fixed_pv;
                                break;
                            }
                        }
                    }
                }
                if (fixed_pv > 0) {
                    over_acc_pv = 0;
                    max_acc_pv = 0;
                    for (const auto &s : nets) {
                        if (!s.locked && !s.data() && s.pins.size() >= 3) {
                            int pv = compute_net_max_path_vias(s, false);
                            max_acc_pv = max(max_acc_pv, pv);
                            if (pv > max_acc_vias) ++over_acc_pv;
                        }
                    }
                }
            }
            bool acc_ok = (over_acc_pv == 0) || (iter >= max_iters - 2) ||
                          (exact_data_vias <= 0 && clean_zero_conf >= 6);
            if (!nc && !missing && !bad_data_v && acc_ok && ++clean >= clean_passes) {
                routed_ok = true;
                break;
            }
            if (nc > 0 && nc <= 16 && missing == 0 && iter >= 25 && iter % 5 == 0) {
                for (int k : order) {
                    if (!nets[k].locked && net_conflicts(nets[k], false) > 0) {
                        improve_neighborhood(k, rng, iter / 5);
                    }
                }
            }
        }
        if (!routed_ok && clean > 0) {
            routed_ok = true;
        }
        if (!routed_ok) {
            if (!best_nets.empty()) {
                for (const auto &s : nets) if (!s.locked) stamp_net(s, -1);
                nets.swap(best_nets);
                for (const auto &s : nets) if (!s.locked) stamp_net(s, 1);
                log << "best missing=" << best_score[0] << " conflict=" << best_score[1] << endl;
            }
            int shown = 0;
            log << "STUCK:";
            for (auto &s : nets) {
                if (s.locked) continue;
                int c = s.paths.empty() ? 9999 : net_conflicts(s, false);
                if (c > 0 && shown++ < 12) {
                    log << " " << s.name << "(" << c << ")";
                }
            }
            log << endl;
        }

        if (routed_ok && solved.exchange(true)) return 1;
        if (routed_ok) {
            post_converge_soft_fwd = true;
            for (int pass = 0; pass < 2; ++pass) {
                int rem = 0;
                for (int k : order) {
                    Net &s = nets[k];
                    if (s.locked || !net_has_flyby_backtap_or_wrap(s)) continue;
                    for (int att = 0; att < 20; ++att) {
                        improve_neighborhood(k, rng, att);
                        if (!net_has_flyby_backtap_or_wrap(s)) break;
                    }
                    if (net_has_flyby_backtap_or_wrap(s)) ++rem;
                }
                if (rem == 0) break;
            }
        }

        if (routed_ok && refine_rounds > 0) {
            for (int r = 0; r < refine_rounds; ++r) {
                int changed = 0, holes = 0, errors = 0;
                shuffle(order.begin(), order.end(), rng);
                for (int k : order) {
                    Net &s = nets[k];
                    if (s.locked) continue;
                    if (r > 1 && !net_conflicts(s, false) && s.data() && score_net(s) < 4300 && (rng() % 4)) {
                        continue;
                    }
                    changed += improve_neighborhood(k, rng, r);
                }
                for (auto &s : nets) {
                    if (!s.locked) errors += net_conflicts(s, false);
                    for (const auto &p : s.paths) {
                        for (size_t j = 1; j < p.size(); ++j) {
                            holes += is_jump(p[j], p[j - 1]);
                        }
                    }
                }
                log << "refine " << r << " changed=" << changed
                     << " vias=" << holes << " errors=" << errors << endl;
            }
        }
        if (routed_ok && enable_cpp_length_match) {
            int rem_err = 0;
            for (auto &s : nets) {
                if (!s.locked) rem_err += net_conflicts(s, false);
            }
            if (rem_err == 0) {
                run_length_match_pass(rng);
            }
        }
        return routed_ok ? 0 : 1;
    }
};

static string get_arg(int argc, char **argv, const string &flag, const string &def = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (string(argv[i]) == flag) return argv[i + 1];
    }
    return def;
}

int main(int argc, char **argv) {
    try {
        string board_file = get_arg(argc, argv, "--board");
        string out_file = get_arg(argc, argv, "--out");
        string row_file = get_arg(argc, argv, "--row");
        if (!row_file.empty() && !out_file.empty()) return xp::row::run(row_file, out_file);
        if (board_file.empty() || out_file.empty()) {
            cerr << "Usage: native_octilinear --board BOARD.txt --out ROUTES.txt "
                    "[--seed N] [--portfolio K] [--via-cost N] [--spread N] [--iters N] "
                    "[--mode fly_by|t_topology|daisy_chain|star|multidrop] "
                    "[--style relaxed|compact|corridor] [--locked LOCKED.txt] "
                    "[--exact-data-vias N] [--open-r2 R] "
                    "[--ortho-bias N] [--inner-bonus N] "
                    "[--max-data-vias N] [--max-acc-vias N] "
                    "[--refine-input SEED.txt --refine-rounds R]\n";
            return 2;
        }
        int seed = stoi(get_arg(argc, argv, "--seed", "1"));
        int target_via = stoi(get_arg(argc, argv, "--via-cost", "420"));
        int sep = stoi(get_arg(argc, argv, "--spread", "6"));
        int max_iters = stoi(get_arg(argc, argv, "--iters", "160"));
        int refine_rounds = stoi(get_arg(argc, argv, "--refine-rounds", "0"));
        int cli_exact_data_vias = stoi(get_arg(argc, argv, "--exact-data-vias", "-1"));
        int cli_open_r2 = stoi(get_arg(argc, argv, "--open-r2", "-1"));
        int cli_max_data_vias = stoi(get_arg(argc, argv, "--max-data-vias", "-1"));
        int cli_max_acc_vias = stoi(get_arg(argc, argv, "--max-acc-vias", "-1"));
        int cli_ortho_bias = stoi(get_arg(argc, argv, "--ortho-bias", "-1"));
        distance_weight_pct = clamp(stoi(get_arg(argc, argv, "--distance-weight-pct", "0")), 0, 500);
        clean_passes = clamp(stoi(get_arg(argc, argv, "--clean-passes", "6")), 1, 10);
        data_inner_cost = stoi(get_arg(argc, argv, "--data-inner-cost", "0"));
        int cli_inner_bonus = stoi(get_arg(argc, argv, "--inner-bonus", "-1"));
        enable_cpp_length_match = (stoi(get_arg(argc, argv, "--length-match", "0")) != 0);
        string mode = get_arg(argc, argv, "--mode", "fly_by");
        string style = get_arg(argc, argv, "--style", "compact");
        string locked_file = get_arg(argc, argv, "--locked");
        string refine_input = get_arg(argc, argv, "--refine-input");

        mode_tree = (mode == "t_topology");
        mode_multidrop = (mode == "multidrop");
        mode_star = (mode == "star");
        mode_daisy = (mode == "daisy_chain");
        mode_corridor = (style == "corridor");
        mode_compact = (style == "compact");
        use_guided = !locked_file.empty();

        vector<Net> initial;
        read_board_file(initial, board_file, cli_exact_data_vias, cli_open_r2,
                        cli_max_data_vias, cli_max_acc_vias,
                        cli_ortho_bias, cli_inner_bonus);
        RouteWorker primary(initial);
        if (use_guided) {
            primary.load_routes(locked_file, true);
            initial = primary.nets;
        }
        if (!refine_input.empty()) {
            mt19937 rng(seed);
            vector<int> order(initial.size());
            iota(order.begin(), order.end(), 0);
            if (refine_rounds > 0) {
                int status = primary.run_refine(out_file, refine_input, rng, refine_rounds, order);
                cerr << primary.log.str();
                return status;
            }
            if (enable_cpp_length_match) {
                primary.load_routes(refine_input, false);
                for (auto &s : primary.nets) {
                    if (!s.locked && (s.paths.empty() || primary.net_conflicts(s, false)))
                        throw runtime_error("Cannot length-match incomplete or conflicting input");
                }
                primary.run_length_match_pass(rng);
                primary.save_routes(out_file);
                cerr << primary.log.str();
                return 0;
            }
        }

        const int count = stoi(get_arg(argc, argv, "--portfolio", "1"));
        if (count < 1 || count > 16) throw runtime_error("--portfolio must be in [1, 16]");
        atomic<bool> solved{false};
        vector<future<unique_ptr<RouteWorker>>> others;
        for (int j = 1; j < count; ++j) {
            others.push_back(async(launch::async, [&, j]() -> unique_ptr<RouteWorker> {
                auto worker = make_unique<RouteWorker>(initial);
                for (const auto &net : worker->nets) {
                    if (net.locked) worker->stamp_net(net, 1);
                }
                int result = worker->solve(int(unsigned(seed) + unsigned(j) * 6u), max_iters,
                                           target_via, sep, refine_rounds, solved);
                if (result == 0) worker->best_score[0] = -1;
                return worker;
            }));
        }
        int status = primary.solve(seed, max_iters, target_via, sep, refine_rounds, solved);
        unique_ptr<RouteWorker> winner;
        for (auto &job : others) {
            auto candidate = job.get();
            if (status != 0 && candidate->best_score < (winner ? winner->best_score : primary.best_score))
                winner = std::move(candidate);
        }
        auto &result = winner ? *winner : primary;
        result.save_routes(out_file);
        cerr << result.log.str();
        return winner && winner->best_score[0] < 0 ? 0 : status;
    } catch (const exception &e) {
        cerr << "ERROR: " << e.what() << endl;
        return 3;
    }
}
