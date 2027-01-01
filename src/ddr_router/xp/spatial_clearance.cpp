// Exact narrow phase for batches of equal-order polylines. The caller uses
// one STRtree query for the entire batch and passes only nearby obstacles.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <memory>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define XP_EXPORT extern "C" __declspec(dllexport)
#else
#define XP_EXPORT extern "C"
#endif

namespace {
struct Point {
    double x, y;
    Point operator-(Point q) const { return {x - q.x, y - q.y}; }
    double dot(Point q) const { return x * q.x + y * q.y; }
    double cross(Point q) const { return x * q.y - y * q.x; }
};

inline double point_segment2(Point p, Point a, Point b) {
    Point v = b - a, w = p - a;
    double vv = v.dot(v);
    double t = vv > 0.0 ? std::clamp(w.dot(v) / vv, 0.0, 1.0) : 0.0;
    Point d = {w.x - t * v.x, w.y - t * v.y};
    return d.dot(d);
}

inline bool too_close(Point a, Point b, Point c, Point d, double r2) {
    Point v = b - a, w = d - c;
    if (v.cross(c - a) * v.cross(d - a) < 0.0 &&
        w.cross(a - c) * w.cross(b - c) < 0.0) return true;
    return point_segment2(c, a, b) < r2 || point_segment2(d, a, b) < r2 ||
           point_segment2(a, c, d) < r2 || point_segment2(b, c, d) < r2;
}

// A segment can lie entirely inside an oriented pad without cutting an
// edge. The test also works for non-rectangular simple polygon keepouts.
inline bool inside(Point p, const Point* ring, int n) {
    bool odd = false;
    for (int i = 1; i < n; ++i) {
        Point a = ring[i - 1], b = ring[i];
        if ((a.y > p.y) != (b.y > p.y) &&
            p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) odd = !odd;
    }
    return odd;
}
}  // namespace

// obs rows are [coordinate offset, count, filled polygon flag].
// bounds rows are [xmin, ymin, xmax, ymax], unexpanded in board mm.
XP_EXPORT void xp_clear_batch(
    int count, int order, const Point* paths, int nearby,
    const int32_t* ids, const double* clearance, const int32_t* obs,
    const Point* coords, const double* bounds, uint8_t* valid) {
    for (int k = 0; k < count; ++k) {
        const Point* path = paths + k * order;
        for (int i = 1; i < order && valid[k]; ++i) {
            Point a = path[i - 1], b = path[i];
            double x0 = std::min(a.x, b.x), x1 = std::max(a.x, b.x);
            double y0 = std::min(a.y, b.y), y1 = std::max(a.y, b.y);
            for (int j = 0; j < nearby; ++j) {
                int id = ids[j];
                const double* box = bounds + 4 * id;
                double r = clearance[j];
                if (r <= 0 || box[0] > x1 + r || box[2] < x0 - r ||
                    box[1] > y1 + r || box[3] < y0 - r) continue;
                const int32_t* geom = obs + 3 * id;
                const Point* points = coords + geom[0];
                int n = geom[1];
                bool hit = n == 1 && point_segment2(points[0], a, b) < r * r;
                if (!hit && geom[2]) hit = inside(a, points, n);
                for (int m = 1; m < n && !hit; ++m)
                    hit = too_close(a, b, points[m - 1], points[m], r * r);
                if (hit) {
                    valid[k] = 0;
                    break;
                }
            }
        }
    }
}

// Rasterize expanded copper into a rectangular search window. A final exact
// segment check is still required after attaching off-grid via coordinates.
XP_EXPORT void xp_clear_grid(
    int width, int height, double x0, double y0, double pitch, int nearby,
    const int32_t* ids, const double* clearance, const int32_t* obs,
    const Point* coords, const double* bounds, uint8_t* cost) {
    for (int j = 0; j < nearby; ++j) {
        int id = ids[j];
        const double* box = bounds + 4 * id;
        const int32_t* geom = obs + 3 * id;
        const Point* points = coords + geom[0];
        int n = geom[1];
        double r = clearance[j];
        double band = r + 0.19;
        int xmin = std::max(0, int(std::floor((box[0] - x0 - band) / pitch)));
        int xmax = std::min(width - 1, int(std::ceil((box[2] - x0 + band) / pitch)));
        int ymin = std::max(0, int(std::floor((box[1] - y0 - band) / pitch)));
        int ymax = std::min(height - 1, int(std::ceil((box[3] - y0 + band) / pitch)));
        for (int y = ymin; y <= ymax; ++y) {
            for (int x = xmin; x <= xmax; ++x) {
                uint8_t& c = cost[y * width + x];
                if (c == 255) continue;
                Point p{x0 + x * pitch, y0 + y * pitch};
                Point v = p - points[0];
                double sq = v.dot(v);
                if (geom[2] && inside(p, points, n)) sq = 0;
                for (int k = 1; k < n; ++k)
                    sq = std::min(sq, point_segment2(p, points[k-1], points[k]));
                // Bound the error between two adjacent samples of a circle.
                if (sq < r * r + 0.5 * pitch * pitch) c = 255;
                else if (sq < band * band) c = std::max(c, uint8_t(18 * (band - std::sqrt(sq)) / 0.19));
            }
        }
    }
}

// Connect a terminal to any point on the existing tree. Restrict interior
// bends to 45 degrees. The returned path runs from tree to new terminal.
XP_EXPORT int xp_tree_branch(int width, int height, const uint8_t* cost,
                             int terminal, int n, const int32_t* roots, int32_t* path) {
    struct State {
        int f, g, pos;
        bool operator<(State other) const {
            return f != other.f ? f > other.f : (g != other.g ? g < other.g : pos > other.pos);
        }
    };
    const int size = width * height;
    const int dx[8] = {1,1,0,-1,-1,-1,0,1}, dy[8] = {0,1,1,1,0,-1,-1,-1};
    std::vector<int> distance(size, 0x7fffffff), prev(size, -1);
    std::vector<int8_t> direction(size, -1);
    std::priority_queue<State> open;
    const int tx = terminal % width, ty = terminal / width;
    auto offer = [&](int pos, int g, int parent, int d) {
        if (g >= distance[pos] || cost[pos] == 255) return;
        distance[pos] = g;
        prev[pos] = parent;
        direction[pos] = int8_t(d);
        int a = std::abs(pos % width - tx), b = std::abs(pos / width - ty);
        open.push({g + 100 * std::max(a, b) + 41 * std::min(a, b), g, pos});
    };
    for (int k = 0; k < n; ++k) offer(roots[k], 0, -1, -1);
    while (!open.empty()) {
        auto current = open.top();
        open.pop();
        int i = current.pos;
        if (i == terminal) {
            int length = 0;
            for (; i >= 0; i = prev[i]) path[length++] = i;
            std::reverse(path, path + length);
            return length;
        }
        if (current.g != distance[i]) continue;
        int d0 = direction[i], x = i % width, y = i / width;
        for (int k = 0; k < (d0 < 0 ? 8 : 3); ++k) {
            int d = d0 < 0 ? k : (d0 + k + 7) & 7;
            int xx = x + dx[d], yy = y + dy[d];
            if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue;
            int target = yy * width + xx;
            int g = current.g + (d & 1 ? 141 : 100) + cost[target];
            if (d0 >= 0 && d != d0) g += 165;
            offer(target, g, i, d);
        }
    }
    return 0;
}

// Reusable spatial index for the two offset rails of a coupled A* search.
// The Python owner holds the immutable row and coordinate arrays alive.
namespace {
struct RailIndex {
    const int32_t *rows, *meta;
    const Point *coords;
    const double *bounds, *holes;
    Point ends[4];
    double hw, clearance, gap, guard, query_pad;
    static constexpr double bin_mm = 2.0;
    std::unordered_map<uint64_t, std::vector<int>> bins;
    int count = 0;
    std::vector<int> large;
    static bool wide(double x0, double y0, double x1, double y1) {
        return std::max({std::abs(x0),std::abs(x1),std::abs(y0),std::abs(y1)}) > 4e9 ||
               ((x1-x0)/bin_mm+2)*((y1-y0)/bin_mm+2)>4096;
    }
    static int tile(double v) { return int(std::floor(v / bin_mm)); }
    static uint64_t key(int x, int y) { return (uint64_t(uint32_t(x)) << 32) | uint32_t(y); }

    void add(int i) {
        const double *b = bounds + 4*i;
        double pad = holes[i] > 0 ? holes[i] + guard + 0.05 : query_pad;
        if (wide(b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad)) {
            large.push_back(i);
            return;
        }
        for (int y = tile(b[1]-pad); y <= tile(b[3]+pad); ++y)
            for (int x = tile(b[0]-pad); x <= tile(b[2]+pad); ++x)
                bins[key(x,y)].push_back(i);
    }

    double margin(Point a, Point b, int net, int partner, double miter) const {
        double x0 = std::min(a.x,b.x), x1 = std::max(a.x,b.x);
        double y0 = std::min(a.y,b.y), y1 = std::max(a.y,b.y);
        double best = guard;
        auto check = [&](int i) {
            const double *box = bounds + 4*i;
            double pad = holes[i] > 0 ? holes[i] + guard + 0.05 : query_pad;
            if (box[0] > x1+pad || box[2] < x0-pad || box[1] > y1+pad || box[3] < y0-pad)
                return best;
            int owner = meta[2*i], kind = meta[2*i+1];
            bool self = owner == net;
            bool other_rail = owner == partner;
            if (self && kind != 1) return best;
            double req = clearance + miter;
            if ((self || other_rail) && kind == 1) {
                bool near = false;
                for (int j = 0; j < 4; j += (self ? 1 : 2)) {
                    Point u = a - ends[j], v = b - ends[j];
                    if (std::min(u.dot(u),v.dot(v)) <= 0.85*0.85) { near = true; break; }
                }
                if (self && near) return best;
                req = self ? 0.165 : (near ? std::min(gap-0.012,clearance) : clearance+0.04);
            } else if (kind == 2 && !other_rail) {
                req = std::max(clearance,0.120) + miter;
            }
            const int32_t *row = rows + 3*i;
            const Point *p = coords + row[0];
            double d2 = point_segment2(*p,a,b);
            if (row[2] && inside(a,p,row[1])) return -1.0;
            for (int j = 1; j < row[1]; ++j) {
                Point c = p[j-1], d = p[j];
                Point u = b-a, v = d-c;
                if (u.cross(c-a)*u.cross(d-a) < 0 && v.cross(a-c)*v.cross(b-c) < 0)
                    return -1.0;
                d2 = std::min({d2, point_segment2(d,a,b),
                               point_segment2(a,c,d),point_segment2(b,c,d)});
            }
            double m = holes[i] > 0 ? std::sqrt(d2) - (holes[i] + miter)
                                     : std::sqrt(d2) - hw - req;
            if (m < 0.0) return m;
            if (!self && !other_rail) best = std::min(best,m);
            return best;
        };
        if (wide(x0,y0,x1,y1)) {
            for (int i=0; i<count; ++i) {
                double m=check(i);
                if (m<0) return m;
            }
            return best;
        }
        for (int i : large) {
            double m=check(i);
            if (m<0) return m;
        }
        for (int y = tile(y0); y <= tile(y1); ++y) {
            for (int x = tile(x0); x <= tile(x1); ++x) {
                auto it = bins.find(key(x,y));
                if (it == bins.end()) continue;
                for (int i : it->second) {
                    double m=check(i);
                    if (m<0) return m;
                }
            }
        }
        return best;
    }
};
}  // namespace

XP_EXPORT RailIndex* xp_rail_create(
    int n, const int32_t *rows, const int32_t *meta, const Point *coords,
    const double *bounds, const double *holes, const Point *ends,
    double hw, double clearance, double gap, double guard) {
    try {
        std::unique_ptr<RailIndex> index(new RailIndex);
        index->count = n;
        index->rows = rows;
        index->meta = meta;
        index->coords = coords;
        index->bounds = bounds;
        index->holes = holes;
        std::copy_n(ends,4,index->ends);
        index->hw = hw;
        index->clearance = clearance;
        index->gap = gap;
        index->guard = guard;
        index->query_pad = hw + std::max(clearance,0.120) + guard + 0.08;
        for (int i = 0; i < n; ++i) index->add(i);
        return index.release();
    } catch (...) { return nullptr; }
}

XP_EXPORT double xp_rail_margin(const RailIndex *index, double x0, double y0, double x1,
                               double y1, int net, int partner, double miter) {
    return index->margin({x0,y0},{x1,y1},net,partner,miter);
}
XP_EXPORT void xp_rail_destroy(RailIndex *index) { delete index; }

// Coupled centerline A*. One state tracks the heading, rail polarity and
// length of the last straight (capped at two steps). Allocate 8x8 tiles
// on demand, so a short escape does not clear an entire board-sized array.
namespace {
struct PairCell {
    double cost[2] = {1e18, 1e18};
    int prev[2] = {-1, -1};
    double edge = -2.0;
};
struct PairQueueItem {
    double f, g;
    int order, state;
    bool operator<(const PairQueueItem& rhs) const {
        if (f != rhs.f) return f > rhs.f;
        if (g != rhs.g) return g > rhs.g;
        return order > rhs.order;
    }
};
struct PairPortal {
    double x, y, heading, sign, cost;
};
struct PairBox {
    double x0, y0, x1, y1, penalty, layer_cost;
    bool covers(double x, double y) const {
        return x >= x0 && y >= y0 && x <= x1 && y <= y1;
    }
};
}  // namespace

// Returns a sequence of [gx, gy, direction, sign, run] states. A failed
// allocation returns -1 so the Python search can take over.
XP_EXPORT int xp_pair_path(
    const RailIndex* rail, const int32_t* grid, const double* region,
    int nstart, const PairPortal* starts, int ngoal, const PairPortal* goals,
    int nban, const int32_t* banned, int ng, int nf, int ns, const PairBox* boxes,
    int has_plane, const uint8_t* plane, int32_t* path) {
    try {
        const int x0=grid[0], y0=grid[1], w=grid[2], h=grid[3], pos=grid[4], neg=grid[5];
        const int min_run=grid[6], limit=grid[7];
        const double step=region[0], half=region[1], rt=std::sqrt(2.0);
        const int dx[8]={1,1,0,-1,-1,-1,0,1}, dy[8]={0,1,1,1,0,-1,-1,-1};
        auto contains = [&](int x, int y) {
            return x>=x0 && x<x0+w && y>=y0 && y<y0+h;
        };
        auto index = [&](int x,int y,int d,int sign) {
            return (((y-y0)*w+(x-x0))*2+int(sign>0))*8+d;
        };
        const int stride=(w+7)/8;
        std::vector<std::unique_ptr<PairCell[]>> tiles(stride*((h+7)/8));
        auto cell = [&](int k) -> PairCell& {
            int x=(k/16)%w, y=(k/16)/w;
            auto& t=tiles[(y/8)*stride+x/8];
            if (!t) t=std::make_unique<PairCell[]>(8*8*16);
            return t[((y&7)*8+(x&7))*16+(k&15)];
        };
        for (int i=0; i<nban; ++i) {
            int x=banned[3*i], y=banned[3*i+1], d=banned[3*i+2];
            if (!contains(x,y) || d<0 || d>=8) return -1;
            for (int sign : {-1,1}) cell(index(x,y,d,sign)).edge=-1;
        }
        auto safe = [&](Point p) {
            return p.x>=region[2] && p.x<=region[4] && p.y>=region[3] && p.y<=region[5];
        };
        auto edge_cost = [&](int x,int y,int d,int sign) {
            int u=x+dx[d], v=y+dy[d];
            if (!contains(u,v)) return -1.0;
            double scale=sign*half*((d&1) ? (1.0/rt) : 1.0);
            double ax=x*step, ay=y*step, bx=u*step, by=v*step;
            double ox=-dy[d]*scale, oy=dx[d]*scale;
            Point a{ax+ox,ay+oy}, b{bx+ox,by+oy}, c{ax-ox,ay-oy}, e{bx-ox,by-oy};
            if (!safe(a) || !safe(b) || !safe(c) || !safe(e)) return -1.0;
            double mp=rail->margin(a,b,pos,neg,0.018);
            if (mp<0.0) return -1.0;
            double mn=rail->margin(c,e,neg,pos,0.018);
            if (mn<0.0) return -1.0;
            double m=std::min(mp,mn), length=step*((d&1) ? rt : 1.0);
            double mx=0.5*(ax+bx), my=0.5*(ay+by), soft=0.0;
            if (ng) {
                double best=1e18;
                for (int i=0; i<ng; ++i) {
                    const auto& box=boxes[i];
                    double r=10.0*std::hypot(std::max({0.0,box.x0-mx,mx-box.x1}),
                                             std::max({0.0,box.y0-my,my-box.y1}));
                    best=std::min(best,box.layer_cost + std::min(2.0*box.penalty,
                        r*box.penalty/24.0 + r*r/160.0));
                }
                soft+=length*best/10.0;
            }
            if (m<rail->guard) soft+=0.65*length*(1.0-m/std::max(rail->guard,1e-6));
            for (int i=ng; i<ng+nf; ++i)
                if (boxes[i].covers(mx,my)) { soft+=3.2*length; break; }
            for (int i=ng+nf; i<ng+nf+ns; ++i)
                if (boxes[i].covers(mx,my)) { soft+=0.85*length; break; }
            if (has_plane && !plane[(y+v-2*y0)*(2*w-1)+x+u-2*x0]) soft+=1.4*length;
            return length+soft;
        };
        std::vector<Point> dest[2];
        std::unordered_map<int,double> landing;
        for (int i=0; i<ngoal; ++i) {
            const auto& g=goals[i];
            dest[g.sign>0].push_back({g.x*step,g.y*step});
            if (contains(int(g.x),int(g.y)))
                landing[index(int(g.x),int(g.y),int(g.heading),int(g.sign))]=g.cost;
        }
        int order=0;
        std::priority_queue<PairQueueItem> queue;
        auto offer = [&](int x,int y,int d,int sign,int run,double g,int prev) {
            const int k=index(x,y,d,sign), r=run-1;
            PairCell& rec=cell(k);
            if (g+(prev>=0 ? 1e-6 : 0.0)>=rec.cost[r]) return;
            rec.cost[r]=g;
            rec.prev[r]=prev;
            double estimate=1e9;
            for (auto p : dest[sign>0]) {
                double a=std::abs(p.x-x*step), b=std::abs(p.y-y*step);
                estimate=std::min(estimate,(a+b)+(rt-2.0)*std::min(a,b));
            }
            queue.push({g+1.12*estimate,g,order++,2*k+r});
        };
        for (int i=0; i<nstart; ++i) {
            const auto& s=starts[i];
            if (!contains(int(s.x),int(s.y))) return -1;
            if (!dest[s.sign>0].empty())
                offer(int(s.x),int(s.y),int(s.heading),int(s.sign),1,s.cost,-1);
        }
        for (int expanded=0; expanded<limit && !queue.empty();) {
            auto cur=queue.top();
            queue.pop();
            int k=cur.state/2, r=cur.state&1;
            if (cur.g>cell(k).cost[r]+1e-7) continue;
            ++expanded;
            if (r+1>=min_run && landing.count(k)) {
                int n=0;
                for (int i=cur.state; i>=0; i=cell(i/2).prev[i&1]) {
                    if (n>=limit) return -1;
                    int* p=path+5*n++;
                    p[0]=x0+(i/32)%w;
                    p[1]=y0+(i/32)/w;
                    p[2]=(i/2)&7;
                    p[3]=(i&16) ? 1 : -1;
                    p[4]=(i&1)+1;
                }
                return n;
            }
            const int x=x0+(k/16)%w, y=y0+(k/16)/w;
            int d=k&7, sign=(k&8) ? 1 : -1;
            for (int j=0; j<(r+1>=min_run ? 3 : 1); ++j) {
                const int nd=(d+(j==2 ? 7 : j))&7;
                auto& cost=cell((k&~7)+nd).edge;
                if (cost==-2.0) cost=edge_cost(x,y,nd,sign);
                if (cost<0) continue;
                offer(x+dx[nd],y+dy[nd],nd,sign,j==0 ? 2 : 1,
                      cur.g+cost+(j==0 ? 0.0 : 0.34),cur.state);
            }
        }
        return 0;
    } catch (...) { return -1; }
}

// Through vias join either side of a local repair. Keep the jump count
// separate from the physical layer so a second drill can return to the start.
XP_EXPORT int xp_bridge(int width, int height, int cap, int exact, const uint8_t* cost,
                        int start, int goal, int min_space, int via_cost, int32_t* path) {
    const int area = width * height;
    struct State {
        int f, g, pos;
        bool operator<(State b) const {
            return f != b.f ? f > b.f : (g != b.g ? g < b.g : pos > b.pos);
        }
    };
    const int dx[8] = {1,1,0,-1,-1,-1,0,1}, dy[8] = {0,1,1,1,0,-1,-1,-1};
    const int cells = (cap+1)*area;
    std::vector<int> dist(cells, 0x7fffffff), prev(cells, -1), drill(cells,-1);
    std::priority_queue<State> open;
    const int tx = goal%width, ty = (goal%area)/width;
    auto offer = [&](int i, int g, int parent, int last) {
        if (g >= dist[i]) return;
        int metal = i % (2*area);
        const int price = cost[metal];
        if (price == 255 || ((metal >= area) != (goal >= area) && i/area == cap)) return;
        g += price;
        if (g >= dist[i]) return;
        dist[i] = g;
        prev[i] = parent;
        drill[i] = last;
        int a = std::abs(i%width-tx), b = std::abs((i%area)/width-ty);
        int h = 100*std::max(a,b) + 41*std::min(a,b);
        if (exact) h += via_cost * (cap - i/area);
        else if ((metal >= area) != (goal >= area)) h += via_cost;
        open.push({g+h, g, i});
    };
    offer(start,0,-1,-1);
    while (!open.empty()) {
        State s = open.top();
        open.pop();
        const int i = s.pos;
        if (s.g != dist[i]) continue;
        if (i % (2*area) == goal && (!exact || i/area == cap)) {
            int n = 0;
            for (int j=i; j >= 0; j=prev[j]) path[n++] = j % (2*area);
            std::reverse(path,path+n);
            return n;
        }
        int x=i%width, y=(i%area)/width;
        int pd = prev[i] < 0 || prev[i]/area != i/area ? -1 : i-prev[i]+width+1;
        for (int d=0; d<8; ++d) {
            int u=x+dx[d], v=y+dy[d];
            if (u<0 || u>=width || v<0 || v>=height) continue;
            int diff = dx[d]+dy[d]*width;
            int penalty = 0;
            if (pd >= 0 && pd != diff+width+1) {
                int dp = (pd%width-1)*dx[d] + (pd/width-1)*dy[d];
                if (dp<=0) continue;
                penalty=100;
            }
            offer(i+diff,s.g+penalty+((d&1) ? 141 : 100),i,drill[i]);
        }
        if (i/area >= cap || cost[2*area+i%area]==255) continue;
        if (drill[i] >= 0) {
            int a=x-drill[i]%width, b=y-drill[i]/width;
            if (a*a+b*b < min_space*min_space) continue;
        }
        offer(i+area,s.g+via_cost,i,i%area);
    }
    return 0;
}
