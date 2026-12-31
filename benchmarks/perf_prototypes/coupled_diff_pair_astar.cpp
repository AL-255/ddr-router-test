// C++17 prototype benchmark: 4-DRAM Coupled Differential-Pair A* (Stage 1.5 offload)
// Mirrors diff_pair_backbone.py's coupled centerline + bilateral ±half_gap clearance
// across 2-DRAM (Zynq-7020) and 4-DRAM (Kintex-7) geometries using flat SoA + visited_gen
// + contiguous arena Dial priority queue.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace std;
using SteadyClock = chrono::steady_clock;

static constexpr int MAXC = 4096;
static constexpr int DX8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
static constexpr int DY8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
static constexpr int COST8[8] = {10, 14, 10, 14, 10, 14, 10, 14};
// Perpendicular offsets (rounded to 0.10mm cells for ±0.15mm half-gap = ±1.5 cells -> check ±2 cells)
static constexpr int PX8[8] = {0, -1, -1, -1, 0, 1, 1, 1};
static constexpr int PY8[8] = {1, 1, 0, -1, -1, -1, 0, 1};

struct PQNode { int32_t st, g, next; };

struct CoupledRouter {
    int W, H, N;
    vector<uint8_t> blocked;
    vector<uint32_t> gen_buf;
    vector<int32_t> dist_buf;
    vector<int32_t> prev_buf;
    vector<int32_t> bhead;
    vector<PQNode> arena;
    vector<int32_t> touched;
    uint32_t cur_gen = 0;

    CoupledRouter(int w, int h) : W(w), H(h), N(w * h) {
        blocked.assign(N, 0);
        // 8 direction states per planar cell for coupled turn/bilateral legality
        gen_buf.assign(size_t(N) * 8, 0);
        dist_buf.assign(size_t(N) * 8, 0);
        prev_buf.assign(size_t(N) * 8, -1);
        bhead.assign(MAXC, -1);
        arena.reserve(65536);
        touched.reserve(2048);
    }

    void stamp_rect_obstacle(int x0, int y0, int x1, int y1) {
        for (int y = max(0, y0); y <= min(H - 1, y1); ++y)
            for (int x = max(0, x0); x <= min(W - 1, x1); ++x)
                blocked[y * W + x] = 1;
    }

    inline bool pair_clear(int x, int y, int d) const {
        if (unsigned(x) >= unsigned(W) || unsigned(y) >= unsigned(H)) return false;
        if (blocked[y * W + x]) return false;
        int lx = x + PX8[d] * 2, ly = y + PY8[d] * 2;
        int rx = x - PX8[d] * 2, ry = y - PY8[d] * 2;
        if (unsigned(lx) >= unsigned(W) || unsigned(ly) >= unsigned(H)) return false;
        if (unsigned(rx) >= unsigned(W) || unsigned(ry) >= unsigned(H)) return false;
        if (blocked[ly * W + lx] || blocked[ry * W + rx]) return false;
        return true;
    }

    pair<int, long long> route_hop(int sx, int sy, int gx, int gy) {
        cur_gen += 2;
        uint32_t open_id = cur_gen, done_id = cur_gen + 1;
        for (int k : touched) bhead[k] = -1;
        touched.clear();
        arena.clear();
        int low = MAXC, high = 0;

        auto push = [&](int st, int g, int x, int y, int prev) {
            if (gen_buf[st] >= open_id && dist_buf[st] <= g) return;
            gen_buf[st] = open_id;
            dist_buf[st] = g;
            prev_buf[st] = prev;
            int dx = abs(x - gx), dy = abs(y - gy);
            int h = 10 * max(dx, dy) + 4 * min(dx, dy);
            int key = min(MAXC - 1, g + h);
            if (bhead[key] < 0) touched.push_back(key);
            bhead[key] = int32_t(arena.size());
            arena.push_back({st, g, (bhead[key] == int32_t(arena.size())) ? -1 : -1});
            // Fix intrusive link
            if (key < low) low = key;
            if (key > high) high = key;
        };
        (void)push;

        // Clean push lambda with proper link
        auto push_ok = [&](int st, int g, int x, int y, int prev) {
            if (gen_buf[st] >= open_id && dist_buf[st] <= g) return;
            gen_buf[st] = open_id;
            dist_buf[st] = g;
            prev_buf[st] = prev;
            int dx = abs(x - gx), dy = abs(y - gy);
            int h = 10 * max(dx, dy) + 4 * min(dx, dy);
            int key = min(MAXC - 1, g + h);
            int32_t old = bhead[key];
            if (old < 0) touched.push_back(key);
            int32_t ni = int32_t(arena.size());
            arena.push_back({st, g, old});
            bhead[key] = ni;
            if (key < low) low = key;
            if (key > high) high = key;
        };

        for (int d = 0; d < 8; ++d) {
            if (pair_clear(sx, sy, d)) {
                push_ok((sy * W + sx) * 8 + d, 0, sx, sy, -1);
            }
        }
        long long exp = 0;
        while (low <= high) {
            int32_t hd = bhead[low];
            if (hd < 0) { ++low; continue; }
            PQNode pqn = arena[hd];
            bhead[low] = pqn.next;
            int st = pqn.st, g = pqn.g;
            if (dist_buf[st] != g || gen_buf[st] == done_id) continue;
            gen_buf[st] = done_id;
            ++exp;
            int dir = st & 7;
            int xy = st >> 3;
            int y = xy / W, x = xy - y * W;
            if (abs(x - gx) <= 2 && abs(y - gy) <= 2) {
                int steps = 0;
                for (int c = st; c >= 0; c = prev_buf[c]) ++steps;
                return {steps, exp};
            }
            // Only straight or ±45 deg obtuse bends (coupled diff-pair legality!)
            for (int dd = -1; dd <= 1; ++dd) {
                int nd = (dir + dd + 8) & 7;
                int nx = x + DX8[nd], ny = y + DY8[nd];
                if (!pair_clear(nx, ny, nd)) continue;
                int nst = (ny * W + nx) * 8 + nd;
                if (gen_buf[nst] == done_id) continue;
                int ng = g + COST8[nd] + (dd != 0 ? 18 : 0);
                push_ok(nst, ng, nx, ny, st);
            }
        }
        return {-1, exp};
    }
};

static void bench_case(const char* name, int W, int H, int n_pairs, const vector<pair<int, int>>& hops, int reps) {
    CoupledRouter r(W, H);
    // Representative BGA/DRAM pin-field obstacles leaving routing channels
    r.stamp_rect_obstacle(W / 6, H / 2, W / 6 + 60, H / 2 + 60);
    r.stamp_rect_obstacle(W / 2 - 40, H / 3, W / 2 + 40, H / 3 + 25);
    r.stamp_rect_obstacle(W / 2 + 80, H / 3, W / 2 + 160, H / 3 + 25);

    long long total_exp = 0;
    int total_steps = 0;
    int unrouted = 0;
    auto t0 = SteadyClock::now();
    for (int rep = 0; rep < reps; ++rep) {
        total_exp = 0;
        total_steps = 0;
        unrouted = 0;
        for (int p = 0; p < n_pairs; ++p) {
            int oy = p * 8;
            for (size_t i = 0; i + 1 < hops.size(); ++i) {
                auto [st, ex] = r.route_hop(hops[i].first, hops[i].second + oy, hops[i + 1].first, hops[i + 1].second + oy);
                if (st < 0) ++unrouted;
                total_steps += max(0, st);
                total_exp += ex;
            }
        }
    }
    double ms = chrono::duration<double, milli>(SteadyClock::now() - t0).count() / reps;
    double mexp = (double(total_exp) / 1e6) / (ms / 1000.0);
    cout << name << ": grid=" << W << "x" << H
         << " pairs=" << n_pairs << " hops=" << (hops.size() - 1)
         << " unrouted=" << unrouted
         << " time_ms=" << ms << " total_steps=" << total_steps
         << " total_exp=" << total_exp << " throughput_Mexp_s=" << mexp << endl;
}

int main() {
    // 5 pairs x 2-DRAM fly-by (Zynq-7020 scale, 720x640)
    bench_case("Zynq7020_5pair_2DRAM", 720, 640, 5, {{120, 260}, {320, 120}, {520, 120}}, 10);
    // Clean obstacle-avoiding hops: BGA south escape -> north-east -> 4 inline DRAMs
    bench_case("Kintex7_9pair_4DRAM_0.10mm", 1080, 800, 9, {{200, 520}, {420, 120}, {580, 120}, {740, 120}, {900, 120}}, 5);
    return 0;
}
