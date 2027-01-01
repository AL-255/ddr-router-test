// Periodic fanout for a row of identical memory packages, on a 0.1 mm grid.
// Only one interval is searched. The caller checks the replicated geometry
// against every real pad, other copper, and the board outline.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xp::row {

struct Pad {
    int id, x, y;
};

struct Layout {
    int period, half_pitch, track_pitch, clock_y, window, beam;
    std::vector<Pad> pads, obstacles;
    int negative() const { return int(pads.size()) - 2; }
    int positive() const { return int(pads.size()) - 1; }
};

using Tracks = std::vector<std::vector<int>>;

// Each intervening track adds two cells of separation and extends the
// clearance envelope one column to either side to allow for 45-degree edges.
// A through hole needs four cells to a trace and five to another hole.
inline int capacity(Pad lower, Pad upper, int period, int count) {
    int dx = std::abs(lower.x - upper.x), dy = lower.y - upper.y;
    dx = std::min(dx, period - dx);
    if (dx * dx + dy * dy < 25 || dy < 4 - std::max(0, dx - 1)) return 0;
    int gap = 2;
    while (gap <= count && dy >= 2 * gap + 4 - std::max(0, dx - gap)) ++gap;
    return gap - 1;
}

// A fixed via sits between tracks. Its rank counts the tracks above it.
// Each directed edge bounds the difference of ranks. Propagating the
// bounds through intervening vias finds bottlenecks in a staggered fence.
inline int limit(Pad a, Pad b, int period, int count) {
    if (a.id >= 0 && b.id >= 0) return capacity(b, a, period, count);
    int dx = std::abs(a.x - b.x), dy = b.y - a.y;
    dx = std::min(dx, period - dx);
    const bool fixed = a.id < 0 && b.id < 0;
    int gap = 1;
    while (gap <= count && dy >= 2 * gap + (fixed ? 6 : gap == 1 ? 2 : 4)
           - std::max(0, dx - gap - int(fixed))) ++gap;
    return gap - 1 - int(a.id < 0 && b.id >= 0);
}

using Limits = std::vector<std::vector<int>>;

inline Limits bounds(const Layout &layout, std::vector<Pad> nodes) {
    const int start = int(nodes.size());
    nodes.insert(nodes.end(), layout.obstacles.begin(), layout.obstacles.end());
    const int size = int(nodes.size());
    Limits matrix(size, std::vector<int>(size));
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            matrix[i][j] = limit(nodes[i], nodes[j], layout.period, int(layout.pads.size()));
    for (int k = start; k < size; k++)
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                matrix[i][j] = std::min(matrix[i][j], matrix[i][k] + matrix[k][j]);
    return matrix;
}

inline std::vector<int> partitions(const Layout &layout, const std::vector<Pad> &taps, int n) {
    const int count = int(taps.size()), total = count + int(layout.obstacles.size());
    auto matrix = bounds(layout, taps);
    std::vector<int> q(total), lo(total), hi(total, count);
    for (int i = 0; i < count; ++i) q[i] = lo[i] = hi[i] = i;
    for (int j = count; j < total; ++j) {
        for (int i = 0; i < count; ++i) {
            lo[j] = std::max(lo[j], i - matrix[j][i]);
            hi[j] = std::min(hi[j], i + matrix[i][j]);
        }
        if (lo[j] > hi[j]) return {};
        const auto &p = layout.obstacles[j-count];
        const int ideal = n + int(std::ceil(double(p.y - layout.clock_y) / layout.track_pitch));
        q[j] = std::clamp(ideal, lo[j], hi[j]);
    }
    for (int i = count; i < total; ++i)
        for (int j = count; j < total; ++j)
            q[j] = std::min(q[j], q[i] + matrix[i][j]);
    return q;
}

struct Prefix {
    std::vector<int> order;
    // Four candidate vias per pad. Each has a deadline in the track order.
    // Assigned pads are marked with 0xff so equivalent suffixes can merge.
    std::string deadlines;
    double cost = 0;
    double score = 0;
};

inline std::vector<Pad> order_taps(const Layout &layout, int clock_rank, int clock_dx) {
    const int count = int(layout.pads.size());
    auto pads = layout.pads;
    std::sort(pads.begin(), pads.end(), [](Pad a, Pad b) {
        return a.y != b.y ? a.y < b.y : a.x < b.x;
    });
    std::vector<Pad> taps;
    std::vector<int> forced;
    const int h = layout.half_pitch;
    for (Pad p : pads) {
        for (int dx : {-h, h}) for (int dy : {-h, h}) {
            taps.push_back({p.id, p.x + dx, p.y + dy});
            int rank = -1;
            if (p.id >= layout.negative()) {
                rank = dx == clock_dx && dy == h
                    ? count - 1 - clock_rank - (p.id == layout.positive()) : -2;
            }
            forced.push_back(rank);
        }
    }
    const int size = int(taps.size());
    const auto limits = bounds(layout, taps);
    for (int i = 0; i < size; ++i) {
        for (const auto &p : layout.obstacles) {
            int dx = std::abs(taps[i].x - p.x), dy = taps[i].y - p.y;
            dx = std::min(dx, layout.period - dx);
            if (dx * dx + dy * dy < 25) forced[i] = -2;
        }
    }

    constexpr char used = char(0xff);
    std::vector<Prefix> beam(1);
    beam[0].deadlines.assign(size, char(count - 1));
    for (int k = 0; k < count; ++k) {
        std::vector<Prefix> next;
        const int slot = count - k - 1;
        const bool clock_slot = slot == clock_rank || slot == clock_rank + 1;
        for (const auto &prev : beam) {
            for (int t = 0; t < size; ++t) {
                if (prev.deadlines[t] == used || prev.deadlines[t] < k) continue;
                if (clock_slot ? forced[t] != k : forced[t] != -1) continue;
                auto remaining = prev.deadlines;
                remaining.replace(t - t % 4, 4, 4, used);
                std::array<int, 64> due{};
                bool possible = true;
                int room = 0, choices = 0;
                for (int i = 0; i < size; i += 4) {
                    if (remaining[i] == used) continue;
                    int latest = -1;
                    for (int j = i; j < i + 4; ++j) {
                        int when = std::min(int(remaining[j]), k + std::max(0, limits[j][t]));
                        remaining[j] = char(when);
                        if (forced[j] == -2 || when < forced[j]) continue;
                        choices += when > k;
                        latest = std::max(latest, when);
                    }
                    if (latest <= k) {
                        possible = false;
                        break;
                    }
                    ++due[latest];
                    room += latest - k;
                }
                if (!possible) continue;
                // At most j-k unassigned pads can fit in the first j-k slots.
                for (int j = k + 1, n = 0; j < count; ++j) {
                    n += due[j];
                    if (n > j - k) { possible = false; break; }
                }
                if (!possible) continue;
                int drift = slot - t / 4;
                double cost = prev.cost + .1 * (drift * drift) + .01 * taps[t].y;
                next.push_back({prev.order, std::move(remaining), cost, cost - .3 * room - .85 * choices});
                next.back().order.push_back(t);
            }
        }
        if (next.empty()) return {};
        std::stable_sort(next.begin(), next.end(), [](const Prefix &a, const Prefix &b) {
            return a.score < b.score;
        });
        std::unordered_set<std::string> distinct;
        beam.clear();
        for (auto &entry : next) {
            if (!distinct.insert(entry.deadlines).second) continue;
            beam.push_back(std::move(entry));
            if (int(beam.size()) == layout.beam) break;
        }
    }
    std::vector<Pad> out;
    for (int t : beam.front().order) out.push_back(taps[t]);
    std::reverse(out.begin(), out.end());
    return out;
}

struct PairStep {
    int a, b, da, db, skew, parent;
    double cost;
};

// Route the two rails as one state. On a 0.1 mm grid the perpendicular
// spacing of parallel diagonals is their vertical separation divided by sqrt(2).
inline bool clock_tracks(const Layout &layout, const std::vector<Pad> &taps,
                         const Tracks &lo, const Tracks &hi, int n, Tracks &rows) {
    const int period = layout.period, center = layout.clock_y;
    std::vector<std::vector<PairStep>> stages(period + 1);
    stages[0].push_back({taps[n].y, taps[n+1].y, 0, 0, 0, -1, 0});
    std::unordered_map<int, int> index;
    for (int k = 1; k <= period; ++k) {
        index.clear();
        const auto &before = stages[k - 1];
        auto &next = stages[k];
        const bool straight = std::abs(k + taps[n].x - period / 2) <= layout.window;
        for (int parent = 0; parent < int(before.size()); ++parent) {
            const auto &p = before[parent];
            for (int da = -1; da <= 1; ++da) for (int db = -1; db <= 1; ++db) {
                int a = p.a + da, b = p.b + db, gap = b - a;
                if (a < lo[n][k] || a > hi[n][k] || b < lo[n+1][k] || b > hi[n+1][k] ||
                    gap < 2 || gap > 12 || p.b - a < 2 || b - p.a < 2) continue;
                if (straight && (a != center || gap != 3)) continue;
                const int skew = p.skew + std::abs(da) - std::abs(db);
                const bool coupled = da == db && (da == 0 ? gap == 3 : gap == 4 || gap == 5);
                const double cost = p.cost + (!coupled) * 10 + std::abs(a - center) * .03
                    + (std::abs(da) + std::abs(db)) * 1.2 + (da != p.da) * 2 + (db != p.db) * 2
                    + std::abs(skew) * .04;
                // Keep one balanced and one unbalanced candidate per position
                // and heading. Stable insertion order resolves equal costs.
                int code = (a * 16 + gap) * 24 + (da + 1) * 8 + (db + 1) * 2 + (skew != 0);
                auto result = index.emplace(code, int(next.size()));
                PairStep node{a, b, da, db, skew, parent, cost};
                if (result.second) next.push_back(node);
                else if (cost < next[result.first->second].cost) next[result.first->second] = node;
            }
        }
        if (next.empty()) return false;
    }
    auto score = [](const PairStep &s) { return s.cost + 500 * std::abs(s.skew); };
    const auto &last = stages.back();
    int pos = 0;
    for (int i = 1; i < int(last.size()); ++i) if (score(last[i]) < score(last[pos])) pos = i;
    for (int k = period; k >= 0; --k) {
        const auto &s = stages[k][pos];
        rows[n][k] = s.a;
        rows[n+1][k] = s.b;
        pos = s.parent;
    }
    return true;
}

inline int bound(int n, int dx) {
    return n == 0 ? -dx : 2 * n + 2 - std::max(0, dx - n);
}

inline Tracks tracks(const Layout &layout, const std::vector<Pad> &taps, int n) {
    const int count = int(taps.size()), period = layout.period;
    const auto split = partitions(layout, taps, n);
    if (split.empty()) return {};
    Tracks lo(count, std::vector<int>(period + 1, -10000));
    Tracks hi(count, std::vector<int>(period + 1, 10000));
    Tracks rows(count, std::vector<int>(period + 1));
    for (int k = 0; k <= period; ++k) {
        int x = k + taps[n].x;
        for (int j = 0; j < int(layout.obstacles.size()); j++) {
            const auto &p = layout.obstacles[j];
            int d = std::abs(x - p.x) % period, q = split[count+j];
            d = std::min(d, period - d);
            for (int i = 0; i < count; i++) {
                if (i >= q) lo[i][k] = std::max(lo[i][k], p.y + bound(i-q+1,d));
                else hi[i][k] = std::min(hi[i][k], p.y - bound(q-i,d));
            }
        }
        for (int j = 0; j < count; ++j) {
            int d = std::abs(x - taps[j].x) % period;
            d = std::min(d, period - d);
            for (int i = 0; i < count; ++i) {
                if (j <= i) lo[i][k] = std::max(lo[i][k], taps[j].y + bound(i - j, d));
                if (j >= i) hi[i][k] = std::min(hi[i][k], taps[j].y - bound(j - i, d));
                if (lo[i][k] > hi[i][k]) return {};
            }
        }
    }
    if (!clock_tracks(layout, taps, lo, hi, n, rows)) return {};
    // Grow both halves from the pair. The previous track in either
    // direction constrains a three-column window, including at the wrap.
    for (int step : {-1, 1}) {
        for (int i = step > 0 ? n + 2 : n - 1; i >= 0 && i < count; i += step) {
            const auto &prev = rows[i - step];
            int target = layout.clock_y + (i - n) * layout.track_pitch;
            for (int k = 0; k < period; ++k) {
                int a = prev[(k + period - 1) % period], b = prev[k], c = prev[k+1];
                int lower = lo[i][k], upper = hi[i][k];
                if (step > 0) lower = std::max(lower, std::max({a,b,c}) + 2);
                else upper = std::min(upper, std::min({a,b,c}) - 2);
                if (lower > upper) return {};
                rows[i][k] = std::clamp(target, lower, upper);
            }
            rows[i][period] = rows[i][0];
        }
    }
    for (int i = 0; i < count; ++i) {
        const auto &row = rows[i];
        if (row.front() != row.back() ||
            row[(taps[i].x - taps[n].x + period) % period] != taps[i].y) return {};
        for (int k = 1; k <= period; ++k) {
            if (std::abs(row[k] - row[k-1]) > 1) return {};
        }
    }
    return rows;
}

// Input is one package in row-local grid units. The last two pads are
// the clock rails in increasing y order. Output ids refer to input order.
inline int run(const std::string &source, const std::string &destination) {
    std::ifstream in(source);
    Layout layout{};
    int count = 0;
    if (!(in >> count >> layout.period >> layout.half_pitch >> layout.track_pitch >>
              layout.clock_y >> layout.window >> layout.beam) ||
        count < 3 || count > 64 || layout.period < 20 || layout.period > 512 ||
        layout.half_pitch < 4 || layout.half_pitch > 8 ||
        layout.track_pitch < 4 || layout.track_pitch > 16 ||
        layout.clock_y < -512 || layout.clock_y > 512 ||
        layout.window < 1 || 2LL * layout.window >= layout.period ||
        layout.beam < 1 || layout.beam > 512) throw std::runtime_error("Bad row geometry");
    for (int id = 0; id < count; ++id) {
        Pad p{id,0,0};
        if (!(in >> p.x >> p.y) || p.x < -layout.period / 2 + layout.half_pitch ||
            p.x > layout.period / 2 - layout.half_pitch || p.y < -512 || p.y > 512)
            throw std::runtime_error("Bad row pad");
        layout.pads.push_back(p);
    }
    int obstacles = 0;
    if (in >> obstacles) {
        if (obstacles < 0 || obstacles > 256) throw std::runtime_error("Bad row via count");
        for (int i = 0; i < obstacles; ++i) {
            Pad p{-1,0,0};
            if (!(in >> p.x >> p.y) || p.x < -layout.period / 2 ||
                p.x > layout.period / 2 || p.y < -512 || p.y > 512)
                throw std::runtime_error("Bad row via");
            layout.obstacles.push_back(p);
        }
    }
    const Pad a = layout.pads[layout.negative()], b = layout.pads[layout.positive()];
    if (a.x != b.x || b.y <= a.y) return 1;
    int rank = 0;
    for (const auto &p : layout.pads) rank += p.y < a.y || (p.y == a.y && p.x < a.x);
    for (int delta : {0, 1, -1, 2, -2, -3, 3, -4, 4, -5, 5}) for (int side : {1,-1}) {
        if (layout.obstacles.empty() && std::abs(delta) > 2) continue;
        const int n = rank + delta;
        if (n < 0 || n > count - 2) continue;
        auto taps = order_taps(layout, n, layout.half_pitch * side);
        if (taps.empty()) continue;
        auto rails = tracks(layout, taps, n);
        if (rails.empty()) continue;
        std::ofstream out(destination);
        for (int i = 0; i < count; ++i) {
            out << taps[i].id << ' ' << taps[i].x << ' ' << taps[i].y;
            for (int y : rails[i]) out << ' ' << y;
            out << '\n';
        }
        if (!out.flush()) throw std::runtime_error("Cannot write row geometry");
        return 0;
    }
    return 1;
}

}  // namespace xp::row
