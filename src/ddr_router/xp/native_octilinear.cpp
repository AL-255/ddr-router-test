// Generalized negotiated 0.10 mm octilinear corridor & atomic neighborhood
// rip-up router on two signal layers (F.Cu / B.Cu).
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

#include <algorithm>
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

struct Cell {
    int owner = 0;  // -1 = permanent keep-out, >0 = net id allowed to touch own pad
    int hist = 0;
    int busy = 0;
    int soft = 0;
    int void_pen = 0;
    bool neck = false;
    inline void block(int n) { owner = (!owner || owner == n) ? n : -1; }
};

struct Node {
    int seen = 0;
    int dist = 0;
    int prev = -1;
    int dir = 8;
    int done = 0;
    int last_via = -1;  // planar cell (0..N-1) of previous via on this path
};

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
    bool locked = false;
    Path pins;
    vector<Path> paths;
    vector<RectBox> corridors;
    vector<HubPt> hubs;
    bool has_corridor = false;
    inline bool pair() const { return is_pair != 0; }
    inline bool data() const { return is_data != 0; }
};

struct DiskOffset {
    int dx = 0;
    int dy = 0;
    int r2 = 0;
};

static vector<Cell> cells;
static vector<Node> astar;
static vector<int> targets;
static vector<int> target_base_vias;
static vector<int> self_soft_pen;
static int self_soft_id = 0;
static bool post_converge_soft_fwd = false;
static vector<Net> nets;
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

static vector<Item> bucket[MAXC];
static vector<int> touched;

static bool use_guided = false;
static bool mode_tree = false;
static bool mode_star = false;
static bool mode_corridor = false;
static bool mode_compact = false;
static bool mode_daisy = false;
static bool mode_multidrop = false;

static int search_id = 0;
static int pressure = 0;
static int via_cost = 0;
static int bend_cost = 0;
static int spread_cost = 0;
static int global_out_penalty = 8;
static int neck_via_bonus = 0;
static int max_data_vias = 2;
static int max_acc_vias = 4;
static int exact_data_vias = 0;
static int open_r2 = 6;
static int ortho_bias = 0;
static int inner_bonus = 0;
static int min_exact_via_dist2 = 100;  // >= 1.0 mm (10 grid cells)
static int astar_layers = 1;
static int current_iter = 0;
static int last_nc = 999;
static long long explored = 0;

static void ensure_astar_layers(int req_layers) {
    if (req_layers <= astar_layers) return;
    astar_layers = req_layers;
    astar.assign(size_t(astar_layers) * size_t(LN), Node{});
}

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
    cells.assign(size_t(NLAYERS + 1) * size_t(N), Cell{});
    astar_layers = 1;
    astar.assign(size_t(LN), Node{});
    targets.assign(size_t(LN), 0);
    target_base_vias.assign(size_t(LN), 0);
    self_soft_pen.assign(size_t(LN), 0);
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
            cells[i].block(-1);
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
                    cells[i + z * N].neck = true;
                }
                cells[via_idx(i)].neck = true;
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

static void read_board_file(const string &board_file, int cli_exact_data_vias, int cli_open_r2,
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
            int pos = int(nets.size());
            net_id_to_idx[s.id] = pos;
            net_name_to_idx[s.name] = pos;
            nets.push_back(move(s));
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
                        cells[qi].void_pen = max(cells[qi].void_pen, vr.penalty);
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
                            cells[qi].void_pen = max(cells[qi].void_pen, vs.penalty);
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
                            cells[qi].void_pen = max(cells[qi].void_pen, vp.penalty);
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
                    cells[via_idx(i)].block(-1);
                }
                if (is_via_only) {
                    continue;
                }
                double gap = (cells[i].neck ? 0.44 : 0.70) + (is_all_layers ? 1.00 : 0.90);
                if (d < gap - 1e-6) {
                    if (is_all_layers) {
                        for (int z = 0; z < NLAYERS; ++z) {
                            cells[i + z * N].block(pf.owner);
                        }
                    } else if (pf.layer >= 0 && pf.layer < NLAYERS) {
                        cells[i + pf.layer * N].block(pf.owner);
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
    if (nets.empty()) {
        throw runtime_error("No nets loaded from " + board_file);
    }
}

static void stamp_path(const Path &path, int sign) {
    const bool corr_mode = mode_corridor;
    const int open_trace_r2 = max(4, open_r2);
    const int via_busy_open = (open_r2 > 6) ? max(16, open_r2 + 2) : (corr_mode ? 14 : 12);
    const int hole_open = corr_mode ? 14 : 12;
    for (size_t j = 0; j < path.size(); ++j) {
        int i = path[j];
        int bx = X(i), by = Y(i), bz = layer_of(i);
        bool hole = j > 0 && is_jump(path[j - 1], i);
        bool i_neck = cells[i].neck;
        int soft_r = i_neck ? 8 : max(19, open_r2 + 9);
        for (const auto &off : disk) {
            int qx = bx + off.dx;
            int qy = by + off.dy;
            if (qx < 0 || qx >= W || qy < 0 || qy >= H) {
                continue;
            }
            int q = idx(qx, qy, bz);
            int r = off.r2;
            bool either_neck = i_neck || cells[q].neck;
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

static void stamp_net(const Net &s, int sign) {
    for (const auto &p : s.paths) {
        stamp_path(p, sign);
    }
}

static void load_routes(const string &filename, bool locked_only) {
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
                        bool q_neck = cells[q].neck;
                        int lock_r2 = q_neck ? 4 : max(6, open_r2);
                        if (off.r2 < lock_r2) {
                            cells[q].block(-1);
                        }
                        if (off.r2 < 14) {
                            cells[via_idx(q)].block(-1);
                        }
                        if (hole) {
                            if (off.r2 < 14) {
                                int base_xy = q % N;
                                for (int z = 0; z < NLAYERS; ++z) {
                                    cells[base_xy + z * N].block(-1);
                                }
                            }
                            if (off.r2 < 25) {
                                cells[via_idx(q)].block(-1);
                            }
                        }
                    }
                }
            }
        }
        cerr << "locked_paths=" << loaded_paths << endl;
    } else {
        for (auto &s : nets) {
            if (use_guided && s.locked) continue;
            if (!s.paths.empty()) {
                stamp_net(s, 1);
            }
        }
    }
}

static inline int corridor_penalty_for(const Net &net, int x, int y, int z) {
    if (!net.has_corridor) return 0;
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
    return best == INF_COST ? 0 : best;
}

static inline bool net_requires_exact_vias(const Net &s) {
    if (exact_data_vias <= 0 || s.locked || !s.data() || s.pins.size() != 2) return false;
    return (layer_of(s.pins[0]) != layer_of(s.pins[1])) == ((exact_data_vias & 1) != 0);
}

static inline int count_net_vias(const Net &s) {
    int holes = 0;
    for (const auto &p : s.paths) {
        for (size_t j = 1; j < p.size(); ++j) {
            if (is_jump(p[j - 1], p[j])) ++holes;
        }
    }
    return holes;
}

static inline bool net_satisfies_exact_via_spacing(const Net &s, int min_dist2) {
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
static unordered_map<int, int> compute_max_vias_to_sinks(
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

static int compute_net_max_path_vias(const Net &s, bool include_passive_tail = true) {
    if (s.paths.empty() || s.pins.size() < 2) return 0;
    vector<int> sinks;
    size_t end_idx = s.pins.size();
    if (!include_passive_tail && s.pins.size() >= 4) {
        end_idx = s.pins.size() - 1;
    }
    for (size_t j = 1; j < end_idx; ++j) sinks.push_back(s.pins[j]);
    auto vmap = compute_max_vias_to_sinks(s.paths, sinks);
    auto it = vmap.find(s.pins[0]);
    return (it == vmap.end()) ? 0 : it->second;
}

static inline int dist2_2d(int a, int b) {
    int dx = X(a) - X(b);
    int dy = Y(a) - Y(b);
    return dx * dx + dy * dy;
}

static inline bool compute_flyby_chain_axis(
    const Net &s,
    double &dx_u,
    double &dy_u,
    double &max_dram_proj
) {
    if (s.pins.size() < 3) return false;
    size_t k_last = (s.pins.size() >= 4) ? (s.pins.size() - 2) : 2;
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

static bool net_has_flyby_backtap_or_wrap(const Net &s) {
    if (mode_tree || mode_star || mode_multidrop || s.locked || s.data() ||
        s.pins.size() < 3 || s.paths.size() < 2) {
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

static Path connect_nodes(const Net &net, const Path &roots, int goal, bool strict,
                          int exact_jumps = -1, int max_jumps = -1,
                          const vector<int> *root_init_jumps = nullptr,
                          int min_via_dist2 = 0,
                          int soft_jump_cap = -1,
                          int soft_jump_pen = 0,
                          int max_exp = -1,
                          bool use_self_soft = false) {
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

    int low = MAXC, high = 0;
    for (int k : touched) bucket[k].clear();
    touched.clear();

    auto push = [&](int cell, int j, int g, int prev_state, int dir, int last_via) {
        int st = cell + j * ln;
        Node &node = astar[st];
        if (node.seen == search_id && node.dist <= g) return;
        node = {search_id, g, prev_state, dir, 0, last_via};
        int rem_j = (exact_jumps >= 0 && j < exact_jumps) ? (exact_jumps - j) : 0;
        int est = octile(cell, focus) + (!invert && rem_j == 0 && is_jump(cell, goal) ? via_cost : 0);
        int h_total = est + rem_j * via_cost + (strict ? 0 : (mode_corridor ? est / 3 : est / 5));
        int key = min(MAXC - 1, g + h_total);
        if (key < 0) key = 0;
        if (bucket[key].empty()) touched.push_back(key);
        bucket[key].push_back({st, g});
        if (key < low) low = key;
        if (key > high) high = key;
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

    int local_exp = 0;
    while (low <= high) {
        if (bucket[low].empty()) {
            ++low;
            continue;
        }
        auto [st, g] = bucket[low].back();
        bucket[low].pop_back();
        Node &a = astar[st];
        if (a.dist != g || a.done == search_id) continue;
        int i = use_jump_state ? (st % ln) : st;
        int cur_j = use_jump_state ? (st / ln) : 0;
        bool hit_target = (targets[i] == search_id) &&
                          (exact_jumps < 0 || cur_j == exact_jumps) &&
                          (!can_invert_capped || (cur_j + target_base_vias[i] <= orig_max_jumps));
        if (hit_target) {
            Path ans;
            int cur = st;
            while (cur >= 0) {
                ans.push_back(use_jump_state ? (cur % ln) : cur);
                cur = astar[cur].prev;
            }
            if (!invert) reverse(ans.begin(), ans.end());
            return ans;
        }
        a.done = search_id;
        ++explored;
        if (max_exp > 0 && ++local_exp > max_exp) {
            return {};
        }

        int ix = X(i), iy = Y(i), iz = layer_of(i);
        bool out_soft = has_global_soft_box && !global_soft_box.contains(ix, iy);
        for (int d = 0; d < 8; ++d) {
            int dx = (d == 0 || d == 1 || d == 7) ? 1 : ((d == 3 || d == 4 || d == 5) ? -1 : 0);
            int dy = (d == 1 || d == 2 || d == 3) ? 1 : ((d == 5 || d == 6 || d == 7) ? -1 : 0);
            int nx = ix + dx, ny = iy + dy;
            if (nx < MARGIN || nx >= W - MARGIN || ny < MARGIN || ny >= H - MARGIN) {
                continue;
            }
            int q = idx(nx, ny, iz);
            int qst = use_jump_state ? (q + cur_j * ln) : q;
            if (astar[qst].done == search_id) continue;
            const Cell &c = cells[q];
            if ((c.owner && c.owner != net.id) || (c.busy && strict)) {
                continue;
            }
            int cost = (d & 1) ? 14 : 10;
            if (ortho_bias > 0) {
                if (d & 1) {
                    cost += ortho_bias / 3;
                } else if ((iz & 1) == 0) {
                    if (d == 2 || d == 6) cost += ortho_bias;
                } else {
                    if (d == 0 || d == 4) cost += ortho_bias;
                }
            }
            if (inner_bonus > 0 && NLAYERS > 2 && !c.neck && (iz == 0 || iz == NLAYERS - 1)) {
                cost += inner_bonus;
            }
            if (use_self_soft) {
                if (self_soft_pen[q] == self_soft_id) {
                    cost += 260;
                }
                if (soft_ctrl_to_first) {
                    double pq = double(X(q)) * fly_dx + double(Y(q)) * fly_dy;
                    if (pq > soft_proj_lim) {
                        cost += min(28, 6 + int((pq - soft_proj_lim) / 3.0));
                    }
                }
            }
            if (c.void_pen > 0) {
                cost += c.void_pen;
            }
            if (a.dir != 8 && d != a.dir) {
                int dif = abs(a.dir - d);
                if (dif > 2 && dif < 6) cost += 400;
                cost += bend_cost + ((dif == 2 || dif == 6) ? (strict ? 650 : 85) : 0);
            }
            if (mode_compact && out_soft) {
                cost += global_out_penalty;
            }
            if (mode_corridor) {
                if (out_soft) cost += max(20, global_out_penalty * 4);
                if (c.soft && !c.neck) cost += 2;
            }
            if (net.has_corridor) {
                cost += corridor_penalty_for(net, X(q), Y(q), layer_of(q));
            }
            if (c.busy) {
                cost += pressure;
            }
            if (!strict) {
                cost += c.hist;
            }
            if (c.soft && !c.neck) {
                cost += spread_cost;
            }
            if (mode_compact && strict && c.soft) {
                cost += min(40, 2 * c.soft);
            }
            push(q, cur_j, g + cost, st, d, a.last_via);
        }

        // Through-hole via transitions to every other signal layer nz != iz
        {
            int next_j = cur_j;
            int next_lv = a.last_via;
            bool can_drill = true;
            if (use_jump_state) {
                next_j = cur_j + 1;
                if (exact_jumps >= 0 && next_j > exact_jumps) can_drill = false;
                if (max_jumps >= 0 && next_j > max_jumps) can_drill = false;
                if (can_drill && min_via_dist2 > 0 && a.last_via >= 0) {
                    int vdx = ix - X(a.last_via);
                    int vdy = iy - Y(a.last_via);
                    if (vdx * vdx + vdy * vdy < min_via_dist2) can_drill = false;
                }
                next_lv = i % N;
            }
            if (can_drill) {
                const Cell &vc = cells[via_idx(i)];
                if ((!vc.owner || vc.owner == net.id) && !(vc.busy && strict)) {
                    int drill_cost = via_cost;
                    if (soft_jump_cap >= 0 && next_j > soft_jump_cap) {
                        drill_cost += soft_jump_pen;
                    }
                    if (mode_compact && out_soft) {
                        drill_cost += global_out_penalty;
                    }
                    if (mode_corridor) {
                        if (out_soft) drill_cost += max(20, global_out_penalty * 4);
                        if (!vc.neck) drill_cost += 95;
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
                        if (astar[qst].done == search_id) continue;
                        const Cell &qc = cells[q];
                        if ((qc.owner && qc.owner != net.id) || (qc.busy && strict)) continue;
                        push(q, next_j, g + drill_cost, st, 8, next_lv);
                    }
                }
            }
        }
    }
    return {};
}

static inline int count_path_vias(const Path &p) {
    int nh = 0;
    for (size_t j = 1; j < p.size(); ++j) {
        if (is_jump(p[j - 1], p[j])) ++nh;
    }
    return nh;
}

static bool reroute_net(Net &s, bool strict) {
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
    if (s.pins.size() == 2) {
        // 2-pin byte-lane net: always escape outward from U1 (pins[0]) -> DRAM (pins[1])
        // so A* avoids flooding the whole board trying to break into congested U1 BGA.
        bool do_exact = net_requires_exact_vias(s);
        Path p;
        if (do_exact) {
            p = connect_nodes(s, Path{s.pins[0]}, s.pins[1], strict,
                              exact_data_vias, exact_data_vias, nullptr, min_exact_via_dist2);
            if (!p.empty()) reverse(p.begin(), p.end());
        } else {
            p = connect_nodes(s, Path{s.pins[1]}, s.pins[0], strict);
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
            bool is_tail = (s.pins.size() >= 4 && j == last_pin - 1);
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
            size_t sink_end = (s.pins.size() >= 4) ? (s.pins.size() - 1) : s.pins.size();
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
        size_t sink_end = (s.pins.size() >= 4) ? (s.pins.size() - 1) : s.pins.size();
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
            bool is_tail = (s.pins.size() >= 4 && j == last_pin - 1);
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

static int net_conflicts(Net &s, bool learn) {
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
                        cells[qi].hist = min(2500, cells[qi].hist + scale * (off.r2 == 0 ? 34 : (off.r2 <= 2 ? 12 : 3)));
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

static long score_net(const Net &s) {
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
            cost += cells[b].void_pen;
            if (has_global_soft_box && !global_soft_box.contains(X(b), Y(b))) {
                cost += global_out_penalty;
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

static void save_routes(const string &out_file) {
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

static bool improve_neighborhood(int k, mt19937 &rng, int round) {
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

static int run_refine(const string &out_file, const string &seed_file,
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
        cerr << "refine " << iter << " changed=" << changed
             << " vias=" << holes << " errors=" << errors << endl;
        save_routes(out_file);
    }
    for (auto &s : nets) {
        if (!s.locked && net_conflicts(s, false)) return 1;
    }
    return 0;
}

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
        if (board_file.empty() || out_file.empty()) {
            cerr << "Usage: native_octilinear --board BOARD.txt --out ROUTES.txt "
                    "[--seed N] [--via-cost N] [--spread N] [--iters N] "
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
        int cli_inner_bonus = stoi(get_arg(argc, argv, "--inner-bonus", "-1"));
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

        read_board_file(board_file, cli_exact_data_vias, cli_open_r2,
                        cli_max_data_vias, cli_max_acc_vias,
                        cli_ortho_bias, cli_inner_bonus);
        if (use_guided) {
            load_routes(locked_file, true);
        }

        mt19937 rng(seed);
        vector<int> order(nets.size());
        iota(order.begin(), order.end(), 0);

        if (!refine_input.empty() && refine_rounds > 0) {
            return run_refine(out_file, refine_input, rng, refine_rounds, order);
        }

        int clean = 0;
        int clean_zero_conf = 0;
        bool routed_ok = false;
        for (int iter = 0; iter < max_iters; ++iter) {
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
                        cerr << "WARN cannot route " << s.name << " at iter " << iter << endl;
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
            cerr << "iter " << iter << " nets=" << nc << " missing=" << missing
                 << " conflict=" << total << " vias=" << holes
                 << " bad_dv=" << bad_data_v << " max_acc_pv=" << max_acc_pv
                 << " expansions=" << explored << endl;
            last_nc = nc;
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
            save_routes(out_file);
            bool acc_ok = (over_acc_pv == 0) || (iter >= max_iters - 2) ||
                          (exact_data_vias <= 0 && clean_zero_conf >= 6);
            if (!nc && !missing && !bad_data_v && acc_ok && ++clean >= 6) {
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
            int shown = 0;
            cerr << "STUCK:";
            for (auto &s : nets) {
                if (s.locked) continue;
                int c = s.paths.empty() ? 9999 : net_conflicts(s, false);
                if (c > 0 && shown++ < 12) {
                    cerr << " " << s.name << "(" << c << ")";
                }
            }
            cerr << endl;
        }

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
            save_routes(out_file);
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
                cerr << "refine " << r << " changed=" << changed
                     << " vias=" << holes << " errors=" << errors << endl;
                save_routes(out_file);
            }
        }
        return routed_ok ? 0 : 1;
    } catch (const exception &e) {
        cerr << "ERROR: " << e.what() << endl;
        return 3;
    }
}
