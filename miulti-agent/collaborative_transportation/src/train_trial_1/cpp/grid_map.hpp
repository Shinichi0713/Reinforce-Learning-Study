#pragma once
#include "config.hpp"
#include <queue>
#include <stack>
#include <algorithm>
#include <numeric>
#include <cmath>

// ============================================================================
// GridMap
// ============================================================================
struct GridMap {
    Eigen::MatrixXi wall;           // W x H, 0=free, 1=wall
    double res;
    Eigen::Vector2d start_pos;
    Eigen::Vector2d start_dir;
    Eigen::Vector2d cargo_pos;
    Eigen::Vector2d goal_pos;
    Eigen::MatrixXi clear_cells;    // Chebyshev distance from wall
    Eigen::MatrixXd field;          // geodesic distance to goal
    Eigen::Tensor<float, 3> flow;   // W x H x 2 flow direction
    double G0 = 1.0;
    int n_corners = 0;
    std::pair<double, double> size_m;

    GridMap() = default;

    std::pair<int, int> cell(const Eigen::Vector2d& p) const {
        int W = wall.rows();
        int H = wall.cols();
        int ix = std::clamp(static_cast<int>(p[0] / res), 0, W - 1);
        int iy = std::clamp(static_cast<int>(p[1] / res), 0, H - 1);
        return {ix, iy};
    }

    double geo(const Eigen::Vector2d& p) const {
        auto [ix, iy] = cell(p);
        double v = field(ix, iy);
        if (std::isfinite(v)) return v;
        return G0 * 1.5;
    }

    Eigen::Vector2f flow_dir(const Eigen::Vector2d& p) const {
        auto [ix, iy] = cell(p);
        return Eigen::Vector2f(flow(ix, iy, 0), flow(ix, iy, 1));
    }

    double clearance_m(const Eigen::Vector2d& p) const {
        auto [ix, iy] = cell(p);
        return std::max(0.0, (clear_cells(ix, iy) - 0.5) * res);
    }

    bool hits(const Eigen::Vector2d& p, double r) const {
        int W = wall.rows();
        int H = wall.cols();
        int ix0 = static_cast<int>((p[0] - r) / res);
        int ix1 = static_cast<int>((p[0] + r) / res);
        int iy0 = static_cast<int>((p[1] - r) / res);
        int iy1 = static_cast<int>((p[1] + r) / res);

        if (p[0] - r < 0 || p[1] - r < 0 || ix1 >= W || iy1 >= H)
            return true;

        for (int ix = std::max(0, ix0); ix <= std::min(W - 1, ix1); ++ix) {
            for (int iy = std::max(0, iy0); iy <= std::min(H - 1, iy1); ++iy) {
                if (wall(ix, iy) == 0) continue;
                double cx = std::clamp(p[0], ix * res, (ix + 1) * res);
                double cy = std::clamp(p[1], iy * res, (iy + 1) * res);
                double dx = cx - p[0];
                double dy = cy - p[1];
                if (dx * dx + dy * dy < r * r) return true;
            }
        }
        return false;
    }
};

// ============================================================================
// Chebyshev distance from walls
// ============================================================================
inline Eigen::MatrixXi cheb_dist_cells(const Eigen::MatrixXi& wall) {
    int W = wall.rows();
    int H = wall.cols();
    Eigen::MatrixXi d = Eigen::MatrixXi::Zero(W, H);
    Eigen::MatrixXi cur = (wall.array() == 0).cast<int>();
    int lvl = 1;
    while (cur.any()) {
        d = d.cwiseMax(cur.array() * lvl);
        Eigen::MatrixXi p = Eigen::MatrixXi::Zero(W + 2, H + 2);
        p.block(1, 1, W, H) = cur;
        Eigen::MatrixXi next = Eigen::MatrixXi::Zero(W, H);
        for (int i = 0; i < W; ++i) {
            for (int j = 0; j < H; ++j) {
                if (!cur(i, j)) continue;
                bool ok = p(i, j + 1) && p(i + 2, j + 1) && p(i + 1, j) && p(i + 1, j + 2)
                       && p(i, j) && p(i, j + 2) && p(i + 2, j) && p(i + 2, j + 2);
                next(i, j) = ok ? 1 : 0;
            }
        }
        cur = next;
        ++lvl;
    }
    return d;
}

// ============================================================================
// Reachability check (BFS)
// ============================================================================
inline bool reachable(const Eigen::MatrixXi& mask, std::pair<int, int> a, std::pair<int, int> b) {
    int W = mask.rows();
    int H = mask.cols();
    if (!mask(a.first, a.second) || !mask(b.first, b.second)) return false;
    Eigen::MatrixXi seen = Eigen::MatrixXi::Zero(W, H);
    std::queue<std::pair<int, int>> q;
    q.push(a);
    seen(a.first, a.second) = 1;
    const int dx[4] = {1, -1, 0, 0};
    const int dy[4] = {0, 0, 1, -1};
    while (!q.empty()) {
        auto [x, y] = q.front(); q.pop();
        if (x == b.first && y == b.second) return true;
        for (int k = 0; k < 4; ++k) {
            int nx = x + dx[k], ny = y + dy[k];
            if (nx >= 0 && nx < W && ny >= 0 && ny < H && mask(nx, ny) && !seen(nx, ny)) {
                seen(nx, ny) = 1;
                q.push({nx, ny});
            }
        }
    }
    return false;
}

// ============================================================================
// Dijkstra on grid
// ============================================================================
inline Eigen::MatrixXd dijkstra(const Eigen::MatrixXi& mask, const Eigen::MatrixXd& cost,
                                 std::pair<int, int> src, double res) {
    int W = mask.rows();
    int H = mask.cols();
    const double SQ2 = std::sqrt(2.0);
    Eigen::MatrixXd dist = Eigen::MatrixXd::Constant(W, H, std::numeric_limits<double>::infinity());
    dist(src.first, src.second) = 0.0;
    using Node = std::pair<double, std::pair<int, int>>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
    pq.push({0.0, src});
    const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    const int dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};

    while (!pq.empty()) {
        auto [d, cell] = pq.top(); pq.pop();
        auto [x, y] = cell;
        if (d > dist(x, y)) continue;
        for (int k = 0; k < 8; ++k) {
            int nx = x + dx[k], ny = y + dy[k];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            if (!mask(nx, ny)) continue;
            if (k >= 4) {
                if (!mask(x, ny) || !mask(nx, y)) continue; // no corner cutting
            }
            double step = (k < 4 ? 1.0 : SQ2) * res * 0.5 * (cost(x, y) + cost(nx, ny));
            double nd = d + step;
            if (nd < dist(nx, ny)) {
                dist(nx, ny) = nd;
                pq.push({nd, {nx, ny}});
            }
        }
    }
    return dist;
}

// ============================================================================
// MapGenerator
// ============================================================================
class MapGenerator {
public:
    MapConfig cfg;
    double robot_r, cargo_r;

    MapGenerator(const MapConfig& c, double rr, double cr)
        : cfg(c), robot_r(rr), cargo_r(cr) {}

    GridMap generate(std::mt19937_64& rng, double difficulty, bool simple = false) {
        double d = simple ? 0.0 : std::clamp(difficulty, 0.0, 1.0);
        auto lerp = [&](double a, double b) { return a + (b - a) * d; };
        double width = lerp(cfg.width_easy, cfg.width_hard);
        int n_edges = simple ? 1 : std::max(2, static_cast<int>(std::round(lerp(cfg.edges_easy, cfg.edges_hard))));

        auto path = walk(rng, n_edges, 1.5 - d);
        std::set<std::pair<int, int>> used(path.begin(), path.end());
        std::vector<std::pair<std::pair<int, int>, std::pair<int, int>>> edges;
        for (size_t i = 0; i + 1 < path.size(); ++i)
            edges.push_back({path[i], path[i + 1]});

        // Add dead-end branches
        int n_branches = static_cast<int>(std::round(lerp(0, cfg.branches_hard)));
        for (int b = 0; b < n_branches && path.size() >= 3; ++b) {
            std::uniform_int_distribution<int> dist(1, static_cast<int>(path.size()) - 2);
            auto u = path[dist(rng)];
            std::vector<std::pair<int, int>> opts;
            for (auto& dir : DIRS) {
                auto v = std::make_pair(u.first + dir.first, u.second + dir.second);
                if (v.first >= 0 && v.first < cfg.lattice_n && v.second >= 0 && v.second < cfg.lattice_n && !used.count(v))
                    opts.push_back(v);
            }
            if (!opts.empty()) {
                std::uniform_int_distribution<int> od(0, static_cast<int>(opts.size()) - 1);
                auto v = opts[od(rng)];
                edges.push_back({u, v});
                used.insert(v);
            }
        }

        double res = cfg.res;
        double size = 2 * cfg.margin + (cfg.lattice_n - 1) * cfg.spacing;
        int W = static_cast<int>(std::ceil(size / res));
        int H = W;

        auto node_pos = [&](const std::pair<int, int>& n) -> Eigen::Vector2d {
            return Eigen::Vector2d(cfg.margin + n.first * cfg.spacing, cfg.margin + n.second * cfg.spacing);
        };

        Eigen::MatrixXi free = Eigen::MatrixXi::Zero(W, H);
        std::vector<double> xs(W), ys(H);
        for (int i = 0; i < W; ++i) xs[i] = (i + 0.5) * res;
        for (int j = 0; j < H; ++j) ys[j] = (j + 0.5) * res;

        for (auto& [u, v] : edges) {
            auto a = node_pos(u), b = node_pos(v);
            Eigen::Vector2d lo = a.cwiseMin(b) - Eigen::Vector2d(width / 2, width / 2);
            Eigen::Vector2d hi = a.cwiseMax(b) + Eigen::Vector2d(width / 2, width / 2);
            for (int i = 0; i < W; ++i) {
                for (int j = 0; j < H; ++j) {
                    if (xs[i] >= lo[0] && xs[i] <= hi[0] && ys[j] >= lo[1] && ys[j] <= hi[1])
                        free(i, j) = 1;
                }
            }
        }
        Eigen::MatrixXi wall = (free.array() == 0).cast<int>();

        auto start = node_pos(path.front());
        auto goal = node_pos(path.back());
        Eigen::Vector2d sdir = node_pos(path[1]) - start;
        sdir.normalize();
        std::uniform_real_distribution<double> cargo_dist(1.3, 2.0);
        Eigen::Vector2d cargo = start + sdir * cargo_dist(rng);

        // Obstacles with passability guarantee
        auto passable = [&](const Eigen::MatrixXi& w) -> bool {
            auto cc = cheb_dist_cells(w);
            Eigen::MatrixXi m = (cc.array() >= 2).cast<int>();
            return reachable(m,
                {static_cast<int>(start[0] / res), static_cast<int>(start[1] / res)},
                {static_cast<int>(goal[0] / res), static_cast<int>(goal[1] / res)});
        };

        int n_obs = static_cast<int>(std::round(lerp(0, cfg.obstacles_hard)));
        for (int o = 0; o < n_obs; ++o) {
            for (int t = 0; t < 40; ++t) {
                std::uniform_int_distribution<int> bw_dist(2, 3), bh_dist(2, 3);
                int bw = bw_dist(rng), bh = bh_dist(rng);
                std::uniform_int_distribution<int> x_dist(1, W - bw - 1), y_dist(1, H - bh - 1);
                int x = x_dist(rng), y = y_dist(rng);
                if (wall.block(x, y, bw, bh).any()) continue;
                Eigen::Vector2d ctr((x + bw / 2.0) * res, (y + bh / 2.0) * res);
                auto dist_to = [&](const Eigen::Vector2d& q) { return (ctr - q).norm(); };
                if (std::min({dist_to(start), dist_to(cargo), dist_to(goal)}) < 2.0) continue;
                auto w2 = wall;
                w2.block(x, y, bw, bh).setOnes();
                if (passable(w2)) {
                    wall = w2;
                    break;
                }
            }
        }

        auto cc = cheb_dist_cells(wall);
        Eigen::MatrixXd cost = 1.0 + 3.0 * ((3 - cc.array().cast<double>()) / 2.0).cwiseMax(0).cwiseMin(1);
        auto gcell = std::make_pair(static_cast<int>(goal[0] / res), static_cast<int>(goal[1] / res));
        auto fld = dijkstra((wall.array() == 0).cast<int>(), cost, gcell, res);

        // Flow direction (4-cell lookahead)
        Eigen::Tensor<float, 3> flow(W, H, 2);
        flow.setZero();
        Eigen::MatrixXi best_x(W, H), best_y(W, H);
        for (int i = 0; i < W; ++i) {
            for (int j = 0; j < H; ++j) {
                double best = fld(i, j);
                best_x(i, j) = i; best_y(i, j) = j;
                for (int k = 0; k < 8; ++k) {
                    int ni = i + (k < 4 ? (k < 2 ? (k == 0 ? 1 : -1) : 0) : (k == 4 || k == 5 ? 1 : -1));
                    int nj = j + (k < 4 ? (k >= 2 ? (k == 2 ? 1 : -1) : 0) : (k == 4 || k == 6 ? 1 : -1));
                    if (ni < 0 || ni >= W || nj < 0 || nj >= H) continue;
                    if (fld(ni, nj) < best) {
                        best = fld(ni, nj);
                        best_x(i, j) = ni; best_y(i, j) = nj;
                    }
                }
            }
        }
        for (int rep = 0; rep < 2; ++rep) {
            Eigen::MatrixXi nx2(W, H), ny2(W, H);
            for (int i = 0; i < W; ++i)
                for (int j = 0; j < H; ++j) {
                    nx2(i, j) = best_x(best_x(i, j), best_y(i, j));
                    ny2(i, j) = best_y(best_x(i, j), best_y(i, j));
                }
            best_x = nx2; best_y = ny2;
        }
        for (int i = 0; i < W; ++i) {
            for (int j = 0; j < H; ++j) {
                double dx = best_x(i, j) - i;
                double dy = best_y(i, j) - j;
                double nrm = std::sqrt(dx * dx + dy * dy);
                if (nrm > 1e-6) {
                    flow(i, j, 0) = static_cast<float>(dx / nrm);
                    flow(i, j, 1) = static_cast<float>(dy / nrm);
                }
            }
        }

        GridMap gm;
        gm.wall = wall;
        gm.res = res;
        gm.start_pos = start;
        gm.start_dir = sdir;
        gm.cargo_pos = cargo;
        gm.goal_pos = goal;
        gm.clear_cells = cc;
        gm.field = fld;
        gm.flow = flow;
        gm.n_corners = std::max(0, static_cast<int>(path.size()) - 2);
        gm.size_m = {W * res, H * res};
        gm.G0 = std::max(gm.geo(cargo), 1.0);
        return gm;
    }

private:
    const std::vector<std::pair<int, int>> DIRS = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    std::vector<std::pair<int, int>> walk(std::mt19937_64& rng, int n_edges, double straight_bias) {
        int N = cfg.lattice_n;
        std::vector<std::pair<int, int>> best;
        std::uniform_int_distribution<int> nd(0, N - 1);
        for (int attempt = 0; attempt < 100; ++attempt) {
            auto cur = std::make_pair(nd(rng), nd(rng));
            std::vector<std::pair<int, int>> path = {cur};
            std::pair<int, int> dr = {0, 0};
            for (int e = 0; e < n_edges; ++e) {
                std::vector<std::pair<std::pair<int, int>, std::pair<int, int>>> c;
                std::vector<double> w;
                for (auto& d : DIRS) {
                    auto nx = std::make_pair(cur.first + d.first, cur.second + d.second);
                    if (nx.first >= 0 && nx.first < N && nx.second >= 0 && nx.second < N
                        && std::find(path.begin(), path.end(), nx) == path.end()) {
                        c.push_back({d, nx});
                        w.push_back(d == dr ? straight_bias : 1.0);
                    }
                }
                if (c.empty()) break;
                std::discrete_distribution<int> dd(w.begin(), w.end());
                int k = dd(rng);
                dr = c[k].first;
                cur = c[k].second;
                path.push_back(cur);
            }
            if (path.size() > best.size()) best = path;
            if (static_cast<int>(path.size()) - 1 >= n_edges) break;
        }
        return best;
    }
};
