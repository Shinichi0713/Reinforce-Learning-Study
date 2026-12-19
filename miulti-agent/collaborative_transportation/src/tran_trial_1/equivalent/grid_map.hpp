#pragma once
#include "config.hpp"
#include <queue>
#include <deque>
#include <set>
#include <random>
#include <limits>
#include <cmath>

namespace cm {

inline IntArray2D cheb_dist_cells(const BoolArray2D& wall) {
    std::size_t W = wall.W, H = wall.H;
    IntArray2D d(W, H, 0);
    BoolArray2D cur(W, H);
    for (std::size_t i = 0; i < W; ++i)
        for (std::size_t j = 0; j < H; ++j)
            cur(i, j) = !wall(i, j);
    int lvl = 1;
    while (true) {
        bool any = false;
        for (std::size_t i = 0; i < W; ++i)
            for (std::size_t j = 0; j < H; ++j)
                if (cur(i, j)) { d(i, j) = lvl; any = true; }
        if (!any) break;
        BoolArray2D nxt(W, H);
        for (std::size_t i = 0; i < W; ++i) {
            for (std::size_t j = 0; j < H; ++j) {
                if (!cur(i, j)) { nxt(i, j) = false; continue; }
                bool stay = true;
                const int di[8] = {1,-1,0,0,1,1,-1,-1};
                const int dj[8] = {0,0,1,-1,1,-1,1,-1};
                for (int dir = 0; dir < 8; ++dir) {
                    int ni = (int)i + di[dir];
                    int nj = (int)j + dj[dir];
                    if (ni < 0 || ni >= (int)W || nj < 0 || nj >= (int)H) { stay = false; break; }
                    if (!cur(ni, nj)) { stay = false; break; }
                }
                nxt(i, j) = stay;
            }
        }
        cur = nxt;
        ++lvl;
    }
    return d;
}

inline bool reachable(const BoolArray2D& mask, std::size_t ax, std::size_t ay, std::size_t bx, std::size_t by) {
    if (!mask(ax, ay) || !mask(bx, by)) return false;
    std::size_t W = mask.W, H = mask.H;
    BoolArray2D seen(W, H, false);
    std::deque<std::pair<std::size_t, std::size_t>> dq;
    seen(ax, ay) = true;
    dq.push_back({ax, ay});
    const int di[4] = {1, -1, 0, 0};
    const int dj[4] = {0, 0, 1, -1};
    while (!dq.empty()) {
        auto [x, y] = dq.front(); dq.pop_front();
        if (x == bx && y == by) return true;
        for (int dir = 0; dir < 4; ++dir) {
            int nx = (int)x + di[dir];
            int ny = (int)y + dj[dir];
            if (nx < 0 || nx >= (int)W || ny < 0 || ny >= (int)H) continue;
            if (!mask(nx, ny) || seen(nx, ny)) continue;
            seen(nx, ny) = true;
            dq.push_back({(std::size_t)nx, (std::size_t)ny});
        }
    }
    return false;
}

inline DoubleArray2D dijkstra(const BoolArray2D& mask, const DoubleArray2D& cost,
                               std::size_t sx, std::size_t sy, double res) {
    std::size_t W = mask.W, H = mask.H;
    DoubleArray2D dist(W, H);
    for (std::size_t i = 0; i < W; ++i)
        for (std::size_t j = 0; j < H; ++j)
            dist(i, j) = std::numeric_limits<double>::infinity();
    using Node = std::pair<double, std::size_t>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
    dist(sx, sy) = 0.0;
    pq.push({0.0, sx * H + sy});
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const double SQ2 = std::sqrt(2.0);
    while (!pq.empty()) {
        auto [d, u] = pq.top(); pq.pop();
        std::size_t x = u / H, y = u % H;
        if (d > dist(x, y)) continue;
        for (int dir = 0; dir < 8; ++dir) {
            int nx = (int)x + di[dir];
            int ny = (int)y + dj[dir];
            if (nx < 0 || nx >= (int)W || ny < 0 || ny >= (int)H) continue;
            if (!mask(nx, ny)) continue;
            if (dir >= 4) {
                if (!mask(x, ny) || !mask(nx, y)) continue;
            }
            double step = (di[dir] != 0 && dj[dir] != 0) ? SQ2 : 1.0;
            double nd = d + step * res * 0.5 * (cost(x, y) + cost(nx, ny));
            if (nd < dist(nx, ny)) {
                dist(nx, ny) = nd;
                pq.push({nd, (std::size_t)nx * H + (std::size_t)ny});
            }
        }
    }
    return dist;
}

struct GridMap {
    BoolArray2D wall;
    double res = 0.25;
    Vec2 start_pos;
    Vec2 start_dir;
    Vec2 cargo_pos;
    Vec2 goal_pos;
    IntArray2D clear_cells;
    DoubleArray2D field;
    DoubleArray2D flow_x, flow_y;
    double G0 = 1.0;
    int n_corners = 0;
    Vec2 size_m;

    std::pair<int, int> cell(const Vec2& p) const {
        int W = (int)wall.W, H = (int)wall.H;
        int ix = (int)std::floor(p.x / res);
        int iy = (int)std::floor(p.y / res);
        ix = std::max(0, std::min(ix, W - 1));
        iy = std::max(0, std::min(iy, H - 1));
        return {ix, iy};
    }

    double geo(const Vec2& p) const {
        auto [ix, iy] = cell(p);
        double v = field(ix, iy);
        return std::isfinite(v) ? v : G0 * 1.5;
    }

    Vec2 flow_dir(const Vec2& p) const {
        auto [ix, iy] = cell(p);
        return Vec2(flow_x(ix, iy), flow_y(ix, iy));
    }

    double clearance_m(const Vec2& p) const {
        auto [ix, iy] = cell(p);
        return std::max(0.0, (clear_cells(ix, iy) - 0.5) * res);
    }

    bool hits(const Vec2& p, double r) const {
        int W = (int)wall.W, H = (int)wall.H;
        int ix0 = (int)std::floor((p.x - r) / res);
        int ix1 = (int)std::floor((p.x + r) / res);
        int iy0 = (int)std::floor((p.y - r) / res);
        int iy1 = (int)std::floor((p.y + r) / res);
        if (p.x - r < 0 || p.y - r < 0 || ix1 >= W || iy1 >= H) return true;
        for (int i = ix0; i <= ix1; ++i)
            for (int j = iy0; j <= iy1; ++j)
                if (wall(i, j)) {
                    double cx = std::clamp(p.x, res * i, res * (i + 1));
                    double cy = std::clamp(p.y, res * j, res * (j + 1));
                    double dx = cx - p.x, dy = cy - p.y;
                    if (dx * dx + dy * dy < r * r) return true;
                }
        return false;
    }
};

class MapGenerator {
public:
    MapConfig cfg;
    double robot_r, cargo_r;
    MapGenerator(const MapConfig& c, double rr, double cr) : cfg(c), robot_r(rr), cargo_r(cr) {}

    GridMap generate(std::mt19937_64& rng, double difficulty, bool simple = false) {
        double d = simple ? 0.0 : clip(difficulty, 0.0, 1.0);
        auto lerp = [&](double a, double b) { return a + (b - a) * d; };
        double width = lerp(cfg.width_easy, cfg.width_hard);
        int n_edges = simple ? 1 : std::max(2, (int)std::round(lerp(cfg.edges_easy, cfg.edges_hard)));
        auto path = walk(rng, n_edges, 1.5 - d);
        std::set<std::pair<int,int>> used(path.begin(), path.end());
        std::vector<std::pair<std::pair<int,int>, std::pair<int,int>>> edges;
        for (std::size_t i = 0; i + 1 < path.size(); ++i)
            edges.push_back({path[i], path[i + 1]});
        // branches
        int n_branches = (int)std::round(lerp(0, cfg.branches_hard));
        for (int b = 0; b < n_branches; ++b) {
            if (path.size() < 3) break;
            std::uniform_int_distribution<std::size_t> uid(1, path.size() - 2);
            auto u = path[uid(rng)];
            std::vector<std::pair<int,int>> opts;
            const int di[4] = {1,-1,0,0};
            const int dj[4] = {0,0,1,-1};
            for (int dir = 0; dir < 4; ++dir) {
                auto v = std::make_pair(u.first + di[dir], u.second + dj[dir]);
                if (v.first >= 0 && v.first < cfg.lattice_n && v.second >= 0 && v.second < cfg.lattice_n && !used.count(v))
                    opts.push_back(v);
            }
            if (!opts.empty()) {
                std::uniform_int_distribution<std::size_t> oid(0, opts.size() - 1);
                auto v = opts[oid(rng)];
                edges.push_back({u, v});
                used.insert(v);
            }
        }
        double res = cfg.res;
        double size = 2 * cfg.margin + (cfg.lattice_n - 1) * cfg.spacing;
        int W = (int)std::ceil(size / res);
        int H = W;
        auto node = [&](const std::pair<int,int>& n) {
            return Vec2(cfg.margin + n.first * cfg.spacing, cfg.margin + n.second * cfg.spacing);
        };
        BoolArray2D free(W, H, false);
        for (const auto& [u, v] : edges) {
            Vec2 a = node(u), b = node(v);
            Vec2 lo(std::min(a.x, b.x) - width / 2, std::min(a.y, b.y) - width / 2);
            Vec2 hi(std::max(a.x, b.x) + width / 2, std::max(a.y, b.y) + width / 2);
            for (int i = 0; i < W; ++i)
                for (int j = 0; j < H; ++j) {
                    double x = (i + 0.5) * res, y = (j + 0.5) * res;
                    if (x >= lo.x && x <= hi.x && y >= lo.y && y <= hi.y) free(i, j) = true;
                }
        }
        BoolArray2D wall(W, H);
        for (int i = 0; i < W; ++i)
            for (int j = 0; j < H; ++j)
                wall(i, j) = !free(i, j);
        Vec2 start = node(path.front());
        Vec2 goal = node(path.back());
        Vec2 sdir = normalize(node(path[1]) - start);
        Vec2 cargo = start + sdir * uniform(rng, 1.3, 2.0);
        // obstacles
        auto passable = [&](const BoolArray2D& w)->bool {
            auto cc = cheb_dist_cells(w);
            BoolArray2D m(w.W, w.H);
            for (std::size_t i = 0; i < w.W; ++i)
                for (std::size_t j = 0; j < w.H; ++j)
                    m(i, j) = cc(i, j) >= 2;
            int sx = (int)std::floor(start.x / res);
            int sy = (int)std::floor(start.y / res);
            int gx = (int)std::floor(goal.x / res);
            int gy = (int)std::floor(goal.y / res);
            return reachable(m, sx, sy, gx, gy);
        };
        int n_obs = (int)std::round(lerp(0, cfg.obstacles_hard));
        for (int o = 0; o < n_obs; ++o) {
            for (int t = 0; t < 40; ++t) {
                int bw = uniform_int(rng, 2, 4);
                int bh = uniform_int(rng, 2, 4);
                int x = uniform_int(rng, 1, W - bw);
                int y = uniform_int(rng, 1, H - bh);
                bool ok = true;
                for (int i = x; i < x + bw; ++i)
                    for (int j = y; j < y + bh; ++j)
                        if (wall(i, j)) { ok = false; break; }
                if (!ok) continue;
                Vec2 ctr((x + bw / 2.0) * res, (y + bh / 2.0) * res);
                auto far_enough = [&](const Vec2& q) { return norm(ctr - q) >= 2.0; };
                if (!far_enough(start) || !far_enough(cargo) || !far_enough(goal)) continue;
                BoolArray2D w2 = wall;
                for (int i = x; i < x + bw; ++i)
                    for (int j = y; j < y + bh; ++j)
                        w2(i, j) = true;
                if (passable(w2)) { wall = w2; break; }
            }
        }
        auto cc = cheb_dist_cells(wall);
        DoubleArray2D cost(W, H);
        for (int i = 0; i < W; ++i)
            for (int j = 0; j < H; ++j)
                cost(i, j) = 1.0 + 3.0 * clip((3 - cc(i, j)) / 2.0, 0.0, 1.0);
        BoolArray2D mask(W, H);
        for (int i = 0; i < W; ++i)
            for (int j = 0; j < H; ++j)
                mask(i, j) = !wall(i, j);
        int gcx = (int)std::floor(goal.x / res);
        int gcy = (int)std::floor(goal.y / res);
        auto fld = dijkstra(mask, cost, gcx, gcy, res);
        // flow
        DoubleArray2D fpad(W + 2, H + 2);
        for (int i = 0; i < W; ++i)
            for (int j = 0; j < H; ++j)
                fpad(i + 1, j + 1) = fld(i, j);
        for (int i = 0; i < W + 2; ++i) { fpad(i, 0) = std::numeric_limits<double>::infinity(); fpad(i, H + 1) = std::numeric_limits<double>::infinity(); }
        for (int j = 0; j < H + 2; ++j) { fpad(0, j) = std::numeric_limits<double>::infinity(); fpad(W + 1, j) = std::numeric_limits<double>::infinity(); }
        GridMap gm;
        gm.wall = wall; gm.res = res; gm.start_pos = start; gm.start_dir = sdir;
        gm.cargo_pos = cargo; gm.goal_pos = goal; gm.clear_cells = cc;
        gm.field = fld; gm.size_m = Vec2(W * res, H * res);
        gm.n_corners = std::max(0, (int)path.size() - 2);
        gm.flow_x.resize(W, H, 0.0);
        gm.flow_y.resize(W, H, 0.0);
        for (int i = 0; i < W; ++i) {
            for (int j = 0; j < H; ++j) {
                double best = fld(i, j);
                int bi = i, bj = j;
                for (int dir = 0; dir < 8; ++dir) {
                    int ni = i + di[dir] + 1, nj = j + dj[dir] + 1;
                    if (fpad(ni, nj) < best) { best = fpad(ni, nj); bi = i + di[dir]; bj = j + dj[dir]; }
                }
                // 2-step lookahead
                for (int step = 0; step < 2; ++step) {
                    int ni = bi, nj = bj;
                    for (int dir = 0; dir < 8; ++dir) {
                        int ti = ni + di[dir] + 1, tj = nj + dj[dir] + 1;
                        if (fpad(ti, tj) < best) { best = fpad(ti, tj); bi = ni + di[dir]; bj = nj + dj[dir]; }
                    }
                }
                double dx = bi - i, dy = bj - j;
                double n = std::sqrt(dx * dx + dy * dy);
                if (n > 0) { dx /= n; dy /= n; }
                gm.flow_x(i, j) = dx; gm.flow_y(i, j) = dy;
            }
        }
        gm.G0 = std::max(gm.geo(cargo), 1.0);
        return gm;
    }

private:
    std::vector<std::pair<int,int>> walk(std::mt19937_64& rng, int n_edges, double straight_bias) {
        int N = cfg.lattice_n;
        std::vector<std::pair<int,int>> best;
        for (int attempt = 0; attempt < 100; ++attempt) {
            std::uniform_int_distribution<int> uid(0, N - 1);
            auto cur = std::make_pair(uid(rng), uid(rng));
            std::vector<std::pair<int,int>> path = {cur};
            std::pair<int,int> dr = {0,0};
            for (int e = 0; e < n_edges; ++e) {
                std::vector<std::pair<std::pair<int,int>, std::pair<int,int>>> cand;
                std::vector<double> w;
                const int di[4] = {1,-1,0,0};
                const int dj[4] = {0,0,1,-1};
                for (int dir = 0; dir < 4; ++dir) {
                    auto nx = std::make_pair(cur.first + di[dir], cur.second + dj[dir]);
                    if (nx.first >= 0 && nx.first < N && nx.second >= 0 && nx.second < N
                        && std::find(path.begin(), path.end(), nx) == path.end()) {
                        cand.push_back({{di[dir], dj[dir]}, nx});
                        w.push_back((di[dir] == dr.first && dj[dir] == dr.second) ? straight_bias : 1.0);
                    }
                }
                if (cand.empty()) break;
                double sum = std::accumulate(w.begin(), w.end(), 0.0);
                std::uniform_real_distribution<double> urd(0.0, sum);
                double r = urd(rng);
                std::size_t k = 0;
                for (double acc = 0.0; k < w.size(); ++k) { acc += w[k]; if (r <= acc) break; }
                if (k >= cand.size()) k = cand.size() - 1;
                dr = cand[k].first; cur = cand[k].second;
                path.push_back(cur);
            }
            if (path.size() > best.size()) best = path;
            if ((int)best.size() - 1 >= n_edges) break;
        }
        return best;
    }

    static double uniform(std::mt19937_64& rng, double lo, double hi) {
        std::uniform_real_distribution<double> d(lo, hi);
        return d(rng);
    }
    static int uniform_int(std::mt19937_64& rng, int lo, int hi) {
        std::uniform_int_distribution<int> d(lo, hi);
        return d(rng);
    }
    const int di[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dj[8] = {0, 0, 1, -1, 1, -1, 1, -1};
};

} // namespace cm
