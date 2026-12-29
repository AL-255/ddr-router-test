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
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

static constexpr int INF_COST = 100000000;
static constexpr int MAXC = 80000;

static int W = 720;
static int H = 640;
static int N = 720 * 640;
static int MARGIN = 12;
static int DIRS[8] = {0};

inline int X(int i) { return i % W; }
inline int Y(int i) { return (i % N) / W; }
inline int layer_of(int i) { return i / N; }
inline int flip_layer(int i) { return i < N ? i + N : i - N; }
inline int idx(int x, int y, int z) { return x + W * y + N * z; }
inline int via_idx(int i) { return 2 * N + (i % N); }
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
    bool neck = false;
    inline void block(int n) { owner = (!owner || owner == n) ? n : -1; }
};

struct Node {
    int seen = 0;
    int dist = 0;
    int prev = -1;
    int dir = 8;
    int done = 0;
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

static int search_id = 0;
static int pressure = 0;
static int via_cost = 0;
static int bend_cost = 0;
static int spread_cost = 0;
static int global_out_penalty = 8;
static int neck_via_bonus = 0;
static int max_data_vias = 2;
static int max_acc_vias = 4;
static long long explored = 0;

static void init_grid(int w, int h, int margin) {
    W = w;
    H = h;
    N = W * H;
    MARGIN = margin;
    DIRS[0] = 1;
    DIRS[1] = 1 + W;
    DIRS[2] = W;
    DIRS[3] = W - 1;
    DIRS[4] = -1;
    DIRS[5] = -1 - W;
    DIRS[6] = -W;
    DIRS[7] = 1 - W;
    cells.assign(3 * N, Cell{});
    astar.assign(2 * N, Node{});
    targets.assign(2 * N, 0);
    disk.clear();
    for (int dx = -5; dx <= 5; ++dx) {
        for (int dy = -5; dy <= 5; ++dy) {
            int r2 = dx * dx + dy * dy;
            if (r2 <= 25) {
                disk.push_back({dx, dy, r2});
            }
        }
    }
    for (int i = 0; i < 2 * N; ++i) {
        int x = X(i), y = Y(i);
        if (x < MARGIN || x >= W - MARGIN || y < MARGIN || y >= H - MARGIN) {
            cells[i].block(-1);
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
                cells[i].neck = true;
                cells[i + N].neck = true;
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

static void read_board_file(const string &board_file) {
    ifstream f(board_file);
    if (!f) {
        throw runtime_error("Cannot open board file: " + board_file);
    }
    bool initialized = false;
    vector<PendingFixed> pending_fixed;
    vector<pair<string, RectBox>> pending_corridors;
    vector<pair<string, HubPt>> pending_hubs;

    string tag;
    while (f >> tag) {
        if (tag == "board") {
            int w, h, m;
            f >> w >> h >> m;
            init_grid(w, h, m);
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
                z = clamp(z, 0, 1);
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
    mark_neck_boxes();

    // Stamp all fixed obstacles (pads, existing power/ground vias, support traces)
    for (const auto &pf : pending_fixed) {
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
                if (d < (pf.layer == 2 ? 3.02 : 3.04)) {
                    cells[via_idx(i)].block(-1);
                }
                if (pf.layer == 3) {
                    continue;
                }
                double gap = (cells[i].neck ? 0.44 : 0.70) + (pf.layer == 2 ? 1.00 : 0.90);
                if (d < gap - 1e-6) {
                    for (int z = 0; z < 2; ++z) {
                        if (pf.layer == 2 || pf.layer == z) {
                            cells[i + z * N].block(pf.owner);
                        }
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
    for (size_t j = 0; j < path.size(); ++j) {
        int i = path[j];
        int bx = X(i), by = Y(i), bz = layer_of(i);
        bool hole = j > 0 && is_jump(path[j - 1], i);
        bool i_neck = cells[i].neck;
        int soft_r = i_neck ? 8 : 19;
        for (const auto &off : disk) {
            int qx = bx + off.dx;
            int qy = by + off.dy;
            if (qx < 0 || qx >= W || qy < 0 || qy >= H) {
                continue;
            }
            int q = idx(qx, qy, bz);
            int r = off.r2;
            bool q_neck = cells[q].neck;
            if (r < (corr_mode && !q_neck ? 6 : 4)) {
                cells[q].busy += sign;
            }
            if (r < soft_r) {
                cells[q].soft += sign;
            }
            if (r < (corr_mode && !q_neck ? 14 : 12)) {
                cells[via_idx(q)].busy += sign;
            }
            if (hole) {
                if (r < (corr_mode && !q_neck ? 14 : 12)) {
                    cells[q].busy += sign;
                    cells[flip_layer(q)].busy += sign;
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
            if (x < 0 || x >= W || y < 0 || y >= H || z < 0 || z > 1) {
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
                        if (off.r2 < 6) {
                            cells[q].block(-1);
                        }
                        if (off.r2 < 14) {
                            cells[via_idx(q)].block(-1);
                        }
                        if (hole) {
                            if (off.r2 < 14) {
                                cells[q].block(-1);
                                cells[flip_layer(q)].block(-1);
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
        if (cb.contains(x, y)) {
            int lp = (cb.layer_pref >= 0 && cb.layer_pref != z) ? cb.penalty / 2 : 0;
            best = min(best, lp);
        } else {
            int dx = x < cb.x0 ? (cb.x0 - x) : (x > cb.x1 ? (x - cb.x1) : 0);
            int dy = y < cb.y0 ? (cb.y0 - y) : (y > cb.y1 ? (y - cb.y1) : 0);
            int dist_out = dx + dy;
            int pen = min(cb.penalty, cb.penalty / 4 + dist_out / 5);
            best = min(best, pen);
        }
    }
    return best == INF_COST ? 0 : best;
}

static Path connect_nodes(const Net &net, const Path &roots, int goal, bool strict) {
    ++search_id;
    const bool invert = (mode_corridor || mode_compact) && !mode_tree && !mode_star &&
                        has_global_soft_box && Y(goal) > (global_soft_box.y0 + global_soft_box.y1) / 2;
    int focus = invert ? roots.front() : goal;
    if (invert) {
        for (int i : roots) targets[i] = search_id;
    } else {
        targets[goal] = search_id;
    }

    int low = MAXC, high = 0;
    for (int k : touched) bucket[k].clear();
    touched.clear();

    auto push = [&](int i, int g, int prev, int dir) {
        Node &node = astar[i];
        if (node.seen == search_id && node.dist <= g) return;
        node = {search_id, g, prev, dir, 0};
        int est = octile(i, focus) + (!invert && is_jump(i, goal) ? via_cost : 0);
        int key = min(MAXC - 1, g + est + (strict ? 0 : (mode_corridor ? est / 3 : est / 5)));
        if (key < 0) key = 0;
        if (bucket[key].empty()) touched.push_back(key);
        bucket[key].push_back({i, g});
        if (key < low) low = key;
        if (key > high) high = key;
    };

    if (invert) {
        push(goal, 0, -1, 8);
    } else {
        for (int i : roots) {
            push(i, 0, -1, 8);
        }
    }

    while (low <= high) {
        if (bucket[low].empty()) {
            ++low;
            continue;
        }
        auto [i, g] = bucket[low].back();
        bucket[low].pop_back();
        Node &a = astar[i];
        if (a.dist != g || a.done == search_id) continue;
        if (targets[i] == search_id) {
            Path ans;
            int cur = i;
            while (cur >= 0) {
                ans.push_back(cur);
                cur = astar[cur].prev;
            }
            if (!invert) reverse(ans.begin(), ans.end());
            return ans;
        }
        a.done = search_id;
        ++explored;

        int ix = X(i), iy = Y(i), iz = layer_of(i);
        bool out_soft = has_global_soft_box && !global_soft_box.contains(ix, iy);
        for (int d = 0; d < 9; ++d) {
            bool drill = (d == 8);
            int q = 0;
            if (drill) {
                q = flip_layer(i);
            } else {
                int dx = (d == 0 || d == 1 || d == 7) ? 1 : ((d == 3 || d == 4 || d == 5) ? -1 : 0);
                int dy = (d == 1 || d == 2 || d == 3) ? 1 : ((d == 5 || d == 6 || d == 7) ? -1 : 0);
                int nx = ix + dx, ny = iy + dy;
                if (nx < MARGIN || nx >= W - MARGIN || ny < MARGIN || ny >= H - MARGIN) {
                    continue;
                }
                q = idx(nx, ny, iz);
            }
            if (astar[q].done == search_id) continue;
            const Cell &c = cells[drill ? via_idx(i) : q];
            if ((c.owner && c.owner != net.id) || (c.busy && strict)) {
                continue;
            }
            int cost = drill ? via_cost : ((d & 1) ? 14 : 10);
            if (!drill && a.dir != 8 && d != a.dir) {
                int dif = abs(a.dir - d);
                if (dif > 2 && dif < 6) cost += 400;
                cost += bend_cost + ((dif == 2 || dif == 6) ? (strict ? 650 : 85) : 0);
            }
            if (mode_compact && out_soft) {
                cost += global_out_penalty;
            }
            if (mode_corridor) {
                if (out_soft) cost += max(20, global_out_penalty * 4);
                if (drill && !c.neck) cost += 95;
                if (!drill && c.soft && !c.neck) cost += 2;
            }
            if (!drill && net.has_corridor) {
                cost += corridor_penalty_for(net, X(q), Y(q), layer_of(q));
            }
            if (c.busy) {
                cost += pressure * (drill ? 5 : 1);
            }
            if (!strict) {
                cost += c.hist;
            }
            if (!drill && c.soft && !c.neck) {
                cost += spread_cost;
            }
            if (mode_compact && strict && !drill && c.soft) {
                cost += min(40, 2 * c.soft);
            }
            push(q, g + cost, i, d);
        }
    }
    return {};
}

static bool reroute_net(Net &s, bool strict) {
    if (s.locked) return true;
    auto old = s.paths;
    stamp_net(s, -1);
    s.paths.clear();

    bool success = true;
    if (s.pins.size() == 2) {
        // Simple 2-pin byte-lane net: route directly sink -> U1
        auto p = connect_nodes(s, Path{s.pins[1]}, s.pins[0], strict);
        if (p.empty()) {
            success = false;
        } else {
            s.paths.push_back(move(p));
        }
    } else if ((mode_tree || mode_star) && !s.hubs.empty()) {
        // Balanced Steiner tree WITHOUT a single-cell hard hub singularity:
        // 1) Connect adjacent DRAMs (excluding passive R_VTT/R_RST tail at end if >=4 pins)
        //    so each net builds a compact balanced span across the DRAM array.
        // 2) Connect the passive tail (if present) from the nearest DRAM end.
        // 3) Connect U1 (pins[0]) to the trunk (preferring cells near the net's staggered
        //    hub bar point s.hubs[0] so U1 enters centrally -> T-tree / star symmetry!).
        auto push_unique_roots = [&](Path &roots, const vector<Path> &paths_src, int max_roots) {
            for (const auto &pp : paths_src) {
                size_t step = max<size_t>(1, pp.size() / 24);
                for (size_t k = 0; k < pp.size(); k += step) {
                    if (int(roots.size()) >= max_roots) return;
                    if (find(roots.begin(), roots.end(), pp[k]) == roots.end()) {
                        roots.push_back(pp[k]);
                    }
                }
            }
        };
        int last_pin = int(s.pins.size()) - 1;
        // Connect DRAM sinks L->R first (pins[1] .. pins[last_pin])
        for (int j = last_pin - 1; j >= 1; --j) {
            Path roots{s.pins[j + 1]};
            if (!s.paths.empty()) {
                const auto &before = s.paths.back();
                int dist = 0;
                for (int k = int(before.size()) - 2; k >= 0; --k) {
                    dist += octile(before[k], before[k + 1]);
                    if (dist > 145) break;
                    if (int(roots.size()) >= 48) break;
                    roots.push_back(before[k]);
                }
            }
            auto path = connect_nodes(s, roots, s.pins[j], strict);
            if (path.empty()) {
                success = false;
                break;
            }
            s.paths.push_back(move(path));
        }
        if (success) {
            // Sort trunk root candidates closest to the net's staggered hub point s.hubs[0]
            // so U1 lands centrally on the DRAM span (forming balanced T / H-tree / Star!).
            int h0_x = clamp(s.hubs[0].x, MARGIN, W - MARGIN - 1);
            int h0_y = clamp(s.hubs[0].y, MARGIN, H - MARGIN - 1);
            int h0_ref = idx(h0_x, h0_y, clamp(s.hubs[0].z, 0, 1));
            Path all_trunk;
            all_trunk.push_back(s.pins[1]);
            push_unique_roots(all_trunk, s.paths, 96);
            sort(all_trunk.begin(), all_trunk.end(), [&](int a, int b) {
                return octile(a, h0_ref) < octile(b, h0_ref);
            });
            // Keep the 32 trunk points nearest the central hub (fallback to full set if blocked)
            Path central_roots(all_trunk.begin(), all_trunk.begin() + min<size_t>(32, all_trunk.size()));
            auto u1_path = connect_nodes(s, central_roots, s.pins[0], strict);
            if (u1_path.empty() && central_roots.size() < all_trunk.size()) {
                u1_path = connect_nodes(s, all_trunk, s.pins[0], strict);
            }
            if (u1_path.empty()) {
                success = false;
            } else {
                s.paths.push_back(move(u1_path));
            }
        }
    } else {
        // fly_by / daisy_chain / multidrop: chain from far end back toward U1.
        // Allow short shared breakout (<= 14.5 mm) at intermediate DRAM pads;
        // in tree/multidrop/star mode allow attaching anywhere on the trunk for j == 0.
        for (int j = int(s.pins.size()) - 2; j >= 0; --j) {
            Path roots{s.pins[j + 1]};
            if (!s.paths.empty()) {
                const auto &before = s.paths.back();
                int dist = 0;
                for (int k = int(before.size()) - 2; k >= 0; --k) {
                    dist += octile(before[k], before[k + 1]);
                    bool allow_long = (mode_tree || mode_star) && j == 0;
                    if (dist > 145 && !allow_long) break;
                    if (int(roots.size()) >= 64) break;
                    roots.push_back(before[k]);
                }
                if (mode_tree && j > 0) {
                    // Multidrop allows short perpendicular drop taps from master spine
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
            auto path = connect_nodes(s, roots, s.pins[j], strict);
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
                    if (q < 2 * N) {
                        int qi = idx(qx, qy, bz);
                        cells[qi].hist = min(2500, cells[qi].hist + scale * (off.r2 == 0 ? 34 : (off.r2 <= 2 ? 12 : 3)));
                        cells[via_idx(qi)].hist = min(2500, cells[via_idx(qi)].hist + 20);
                    } else {
                        cells[2 * N + qx + W * qy].hist = min(2500, cells[2 * N + qx + W * qy].hist + 20 * scale);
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
            if (has_global_soft_box && !global_soft_box.contains(X(b), Y(b))) {
                cost += global_out_penalty;
            }
            prev = a;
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
        for (const auto &p : s.paths) {
            if (p.size() < 2) continue;
            f << s.name;
            for (size_t j = 0; j < p.size(); ++j) {
                if (j > 0 && j + 1 < p.size() &&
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
    for (int i = 0; i < int(nets.size()); ++i) {
        if (i == k || nets[i].locked || nets[i].paths.empty()) continue;
        int dmin = INF_COST;
        for (const auto &p : nets[i].paths) {
            for (size_t idx_p = 0; idx_p < p.size(); idx_p += 2) {
                int q = p[idx_p];
                dmin = min(dmin, octile(focus, q) + (is_jump(focus, q) ? 40 : 0));
            }
        }
        if (dmin < 180) {
            nearby.emplace_back(dmin + int(rng() % 48), i);
        }
    }
    sort(nearby.begin(), nearby.end());
    int take = min(int(nearby.size()), int(rng() % (clashes ? 6 : 4)));
    for (int i = 0; i < take; ++i) {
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
    via_cost = 500 + int(rng() % 1150);
    spread_cost = int(rng() % 11) + 1;
    bend_cost = 40 + int(rng() % 60);
    for (int q : group) {
        if (!reroute_net(nets[q], true)) {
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
                    "[--refine-input SEED.txt --refine-rounds R]\n";
            return 2;
        }
        int seed = stoi(get_arg(argc, argv, "--seed", "1"));
        int target_via = stoi(get_arg(argc, argv, "--via-cost", "420"));
        int sep = stoi(get_arg(argc, argv, "--spread", "6"));
        int max_iters = stoi(get_arg(argc, argv, "--iters", "160"));
        int refine_rounds = stoi(get_arg(argc, argv, "--refine-rounds", "0"));
        string mode = get_arg(argc, argv, "--mode", "fly_by");
        string style = get_arg(argc, argv, "--style", "compact");
        string locked_file = get_arg(argc, argv, "--locked");
        string refine_input = get_arg(argc, argv, "--refine-input");

        mode_tree = (mode == "multidrop" || mode == "t_topology");
        mode_star = (mode == "star");
        mode_daisy = (mode == "daisy_chain");
        mode_corridor = (style == "corridor");
        mode_compact = (style == "compact");
        use_guided = !locked_file.empty();

        read_board_file(board_file);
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
        bool routed_ok = false;
        for (int iter = 0; iter < max_iters; ++iter) {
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
            if (mode_compact && !strict) {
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

            int nc = 0, total = 0, holes = 0, missing = 0;
            for (auto &s : nets) {
                if (s.paths.empty()) {
                    ++missing;
                    ++nc;
                    continue;
                }
                int c = s.locked ? 0 : net_conflicts(s, true);
                if (c > 0) ++nc;
                total += c;
                for (const auto &p : s.paths) {
                    for (size_t j = 1; j < p.size(); ++j) {
                        holes += is_jump(p[j], p[j - 1]);
                    }
                }
            }
            cerr << "iter " << iter << " nets=" << nc << " missing=" << missing
                 << " conflict=" << total << " vias=" << holes
                 << " expansions=" << explored << endl;
            save_routes(out_file);
            if (!nc && !missing && ++clean >= 6) {
                routed_ok = true;
                break;
            }
        }
        if (!routed_ok && clean > 0) {
            routed_ok = true;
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
