#include <optional>
#include <set>
// coop_transport_env.cpp
// Cooperative Transport Environment - C++ Implementation
// Ported from coop_transport_env.py

#include "coop_transport_env.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <cstring>

namespace coopenv {

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------
static inline double clip(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int clip_int(int x, int lo, int hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

// ---------------------------------------------------------------------------
// GridMap
// ---------------------------------------------------------------------------
std::pair<int,int> GridMap::cell(const Vec2& p) const {
    int ix = static_cast<int>(clip(p.x / res, 0.0, size_m.x - 1e-9));
    int iy = static_cast<int>(clip(p.y / res, 0.0, size_m.y - 1e-9));
    return {ix, iy};
}

double GridMap::geo(const Vec2& p) const {
    auto [ix, iy] = cell(p);
    double v = field(ix, iy);
    if (std::isfinite(v)) return v;
    return G0 * 1.5;
}

Vec2 GridMap::flow_dir(const Vec2& p) const {
    auto [ix, iy] = cell(p);
    return flow(ix, iy);
}

double GridMap::clearance_m(const Vec2& p) const {
    auto [ix, iy] = cell(p);
    return std::max(0.0, (clear_cells(ix, iy) - 0.5) * res);
}

bool GridMap::hits(const Vec2& p, double r) const {
    int W = wall.W;
    int H = wall.H;
    int ix0 = static_cast<int>((p.x - r) / res);
    int ix1 = static_cast<int>((p.x + r) / res);
    int iy0 = static_cast<int>((p.y - r) / res);
    int iy1 = static_cast<int>((p.y + r) / res);

    if (p.x - r < 0 || p.y - r < 0 || ix1 >= W || iy1 >= H) return true;

    ix0 = clip_int(ix0, 0, W - 1);
    ix1 = clip_int(ix1, 0, W - 1);
    iy0 = clip_int(iy0, 0, H - 1);
    iy1 = clip_int(iy1, 0, H - 1);

    for (int ix = ix0; ix <= ix1; ++ix) {
        double xs = ix * res;
        double cx = clip(p.x, xs, xs + res);
        for (int iy = iy0; iy <= iy1; ++iy) {
            if (!wall(ix, iy)) continue;
            double ys = iy * res;
            double cy = clip(p.y, ys, ys + res);
            double dx = cx - p.x;
            double dy = cy - p.y;
            if (dx * dx + dy * dy < r * r) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Map helpers (free functions)
// ---------------------------------------------------------------------------
static Matrix2D<int> cheb_dist_cells(const Matrix2D<char>& wall) {
    int W = wall.W, H = wall.H;
    Matrix2D<char> cur(W, H, 0);
    for (int x = 0; x < W; ++x)
        for (int y = 0; y < H; ++y)
            cur(x, y) = !wall(x, y);

    Matrix2D<int> d(W, H, 0);
    int lvl = 1;
    while (true) {
        bool any = false;
        for (int x = 0; x < W; ++x)
            for (int y = 0; y < H; ++y)
                if (cur(x, y)) any = true;
        if (!any) break;

        for (int x = 0; x < W; ++x) {
            for (int y = 0; y < H; ++y) {
                if (cur(x, y)) d(x, y) = lvl;
            }
        }

        Matrix2D<char> nxt(W, H, 0);
        for (int x = 0; x < W; ++x) {
            for (int y = 0; y < H; ++y) {
                if (!cur(x, y)) continue;
                bool ok = true;
                const int dx[8] = {1,-1,0,0,1,1,-1,-1};
                const int dy[8] = {0,0,1,-1,1,-1,1,-1};
                for (int k = 0; k < 8; ++k) {
                    int nx = x + dx[k];
                    int ny = y + dy[k];
                    if (!cur.inBounds(nx, ny) || !cur(nx, ny)) { ok = false; break; }
                }
                nxt(x, y) = ok;
            }
        }
        cur = nxt;
        ++lvl;
    }
    return d;
}

static bool reachable(const Matrix2D<char>& mask, int ax, int ay, int bx, int by) {
    if (!mask.inBounds(ax, ay) || !mask.inBounds(bx, by)) return false;
    if (!mask(ax, ay) || !mask(bx, by)) return false;
    int W = mask.W, H = mask.H;
    Matrix2D<char> seen(W, H, 0);
    std::deque<std::pair<int,int>> dq;
    dq.push_back({ax, ay});
    seen(ax, ay) = 1;
    const int dx[4] = {1,-1,0,0};
    const int dy[4] = {0,0,1,-1};
    while (!dq.empty()) {
        auto [x, y] = dq.front(); dq.pop_front();
        if (x == bx && y == by) return true;
        for (int k = 0; k < 4; ++k) {
            int nx = x + dx[k], ny = y + dy[k];
            if (mask.inBounds(nx, ny) && mask(nx, ny) && !seen(nx, ny)) {
                seen(nx, ny) = 1;
                dq.push_back({nx, ny});
            }
        }
    }
    return false;
}

static Matrix2D<double> dijkstra(const Matrix2D<char>& mask,
                                 const Matrix2D<double>& cost,
                                 int sx, int sy,
                                 double res) {
    int W = mask.W, H = mask.H;
    Matrix2D<double> dist(W, H, std::numeric_limits<double>::infinity());
    using Node = std::pair<double, std::pair<int,int>>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
    dist(sx, sy) = 0.0;
    pq.push({0.0, {sx, sy}});
    const int dx[8] = {1,-1,0,0,1,1,-1,-1};
    const int dy[8] = {0,0,1,-1,1,-1,1,-1};
    const double SQ2 = std::sqrt(2.0);

    while (!pq.empty()) {
        auto [d, pos] = pq.top(); pq.pop();
        auto [x, y] = pos;
        if (d > dist(x, y) + 1e-12) continue;
        for (int k = 0; k < 8; ++k) {
            int nx = x + dx[k], ny = y + dy[k];
            if (!mask.inBounds(nx, ny)) continue;
            if (mask(nx, ny) == 0) continue;
            // corner cutting check
            if (dx[k] != 0 && dy[k] != 0) {
                if (mask(x + dx[k], y) == 0 || mask(x, y + dy[k]) == 0) continue;
            }
            double step = (dx[k] != 0 && dy[k] != 0) ? SQ2 : 1.0;
            double nd = d + step * res * 0.5 * (cost(x, y) + cost(nx, ny));
            if (nd < dist(nx, ny) - 1e-12) {
                dist(nx, ny) = nd;
                pq.push({nd, {nx, ny}});
            }
        }
    }
    return dist;
}

// ---------------------------------------------------------------------------
// MapGenerator
// ---------------------------------------------------------------------------
MapGenerator::MapGenerator(const MapConfig& cfg, double robot_r, double cargo_r)
    : cfg_(cfg), robot_r_(robot_r), cargo_r_(cargo_r) {}

std::vector<std::pair<int,int>> MapGenerator::walk(std::mt19937_64& rng, int n_edges, double straight_bias) {
    int N = cfg_.lattice_n;
    std::uniform_int_distribution<int> dist(0, N - 1);
    std::vector<std::pair<int,int>> best;
    const int DIRS[4][2] = {{1,0}, {-1,0}, {0,1}, {0,-1}};

    for (int attempt = 0; attempt < 100; ++attempt) {
        std::pair<int,int> cur = {dist(rng), dist(rng)};
        std::vector<std::pair<int,int>> path = {cur};
        std::pair<int,int> dr = {0,0};
        bool dead = false;
        for (int e = 0; e < n_edges; ++e) {
            std::vector<std::pair<int,int>> cand;
            std::vector<double> w;
            for (int k = 0; k < 4; ++k) {
                std::pair<int,int> nx = {cur.first + DIRS[k][0], cur.second + DIRS[k][1]};
                if (nx.first < 0 || nx.first >= N || nx.second < 0 || nx.second >= N) continue;
                bool inpath = false;
                for (auto& p : path) if (p == nx) { inpath = true; break; }
                if (inpath) continue;
                cand.push_back({DIRS[k][0], DIRS[k][1]});
                w.push_back((DIRS[k][0] == dr.first && DIRS[k][1] == dr.second) ? straight_bias : 1.0);
            }
            if (cand.empty()) { dead = true; break; }
            double sum = 0.0;
            for (double val : w) sum += val;
            std::uniform_real_distribution<double> udist(0.0, sum);
            double pick = udist(rng);
            int sel = 0;
            double acc = w[0];
            while (acc < pick && sel + 1 < (int)w.size()) { acc += w[++sel]; }
            dr = cand[sel];
            cur = {cur.first + dr.first, cur.second + dr.second};
            path.push_back(cur);
        }
        if ((int)path.size() > (int)best.size()) best = path;
        if ((int)path.size() - 1 >= n_edges) break;
    }
    return best;
}

bool MapGenerator::passable(const Matrix2D<char>& wall, const Vec2& start, const Vec2& goal, double res) {
    Matrix2D<int> cc = cheb_dist_cells(wall);
    int W = wall.W, H = wall.H;
    Matrix2D<char> m(W, H, 0);
    for (int x = 0; x < W; ++x)
        for (int y = 0; y < H; ++y)
            m(x, y) = (cc(x, y) >= 2);
    int sax = static_cast<int>(start.x / res);
    int say = static_cast<int>(start.y / res);
    int gax = static_cast<int>(goal.x / res);
    int gay = static_cast<int>(goal.y / res);
    return reachable(m, sax, say, gax, gay);
}

GridMap MapGenerator::generate(std::mt19937_64& rng, double difficulty) {
    double d = clip(difficulty, 0.0, 1.0);
    auto lerp = [&](double a, double b) { return a + (b - a) * d; };
    double width = lerp(cfg_.width_easy, cfg_.width_hard);
    int n_edges = std::max(2, static_cast<int>(std::round(lerp(cfg_.edges_easy, cfg_.edges_hard))));
    auto path = walk(rng, n_edges, 1.5 - d);

    std::set<std::pair<int,int>> used(path.begin(), path.end());
    std::vector<std::pair<std::pair<int,int>, std::pair<int,int>>> edges;
    for (size_t i = 0; i + 1 < path.size(); ++i)
        edges.push_back({path[i], path[i+1]});

    int n_branches = static_cast<int>(std::round(lerp(0.0, static_cast<double>(cfg_.branches_hard))));
    const int DIRS[4][2] = {{1,0}, {-1,0}, {0,1}, {0,-1}};
    for (int b = 0; b < n_branches; ++b) {
        if ((int)path.size() < 3) break;
        std::uniform_int_distribution<int> pdist(1, static_cast<int>(path.size()) - 2);
        auto u = path[pdist(rng)];
        std::vector<std::pair<int,int>> opts;
        for (int k = 0; k < 4; ++k) {
            std::pair<int,int> v = {u.first + DIRS[k][0], u.second + DIRS[k][1]};
            if (v.first >= 0 && v.first < cfg_.lattice_n && v.second >= 0 && v.second < cfg_.lattice_n && !used.count(v))
                opts.push_back(v);
        }
        if (!opts.empty()) {
            std::uniform_int_distribution<int> odist(0, static_cast<int>(opts.size()) - 1);
            auto v = opts[odist(rng)];
            edges.push_back({u, v});
            used.insert(v);
        }
    }

    double res = cfg_.res;
    double size = 2 * cfg_.margin + (cfg_.lattice_n - 1) * cfg_.spacing;
    int W = static_cast<int>(std::ceil(size / res));
    int H = W;
    auto node = [&](const std::pair<int,int>& n) -> Vec2 {
        return Vec2(cfg_.margin + n.first * cfg_.spacing, cfg_.margin + n.second * cfg_.spacing);
    };

    std::vector<double> xs(W), ys(H);
    for (int i = 0; i < W; ++i) xs[i] = (i + 0.5) * res;
    for (int i = 0; i < H; ++i) ys[i] = (i + 0.5) * res;

    Matrix2D<char> free(W, H, 0);
    for (auto& e : edges) {
        Vec2 a = node(e.first);
        Vec2 b = node(e.second);
        Vec2 lo(std::min(a.x, b.x) - width / 2.0, std::min(a.y, b.y) - width / 2.0);
        Vec2 hi(std::max(a.x, b.x) + width / 2.0, std::max(a.y, b.y) + width / 2.0);
        for (int ix = 0; ix < W; ++ix) {
            for (int iy = 0; iy < H; ++iy) {
                if (xs[ix] >= lo.x && xs[ix] <= hi.x && ys[iy] >= lo.y && ys[iy] <= hi.y)
                    free(ix, iy) = 1;
            }
        }
    }
    Matrix2D<char> wall(W, H, 0);
    for (int ix = 0; ix < W; ++ix)
        for (int iy = 0; iy < H; ++iy)
            wall(ix, iy) = !free(ix, iy);

    Vec2 start = node(path.front());
    Vec2 goal = node(path.back());
    Vec2 sdir = normalize(node(path[1]) - start);
    std::uniform_real_distribution<double> cdist(1.3, 2.0);
    Vec2 cargo = start + sdir * cdist(rng);

    int n_obstacles = static_cast<int>(std::round(lerp(0.0, static_cast<double>(cfg_.obstacles_hard))));
    for (int o = 0; o < n_obstacles; ++o) {
        bool placed = false;
        for (int t = 0; t < 40; ++t) {
            std::uniform_int_distribution<int> sdist(2, 4);
            int bw = sdist(rng);
            int bh = sdist(rng);
            std::uniform_int_distribution<int> xdist(1, W - bw - 1);
            std::uniform_int_distribution<int> ydist(1, H - bh - 1);
            int x = xdist(rng);
            int y = ydist(rng);
            bool any = false;
            for (int ix = x; ix < x + bw && !any; ++ix)
                for (int iy = y; iy < y + bh && !any; ++iy)
                    if (wall(ix, iy)) any = true;
            if (any) continue;
            Vec2 ctr((x + bw / 2.0) * res, (y + bh / 2.0) * res);
            auto mn = std::min({norm(ctr - start), norm(ctr - cargo), norm(ctr - goal)});
            if (mn < 2.0) continue;
            Matrix2D<char> w2 = wall;
            for (int ix = x; ix < x + bw; ++ix)
                for (int iy = y; iy < y + bh; ++iy)
                    w2(ix, iy) = 1;
            if (passable(w2, start, goal, res)) {
                wall = w2;
                placed = true;
                break;
            }
        }
    }

    Matrix2D<int> cc = cheb_dist_cells(wall);
    Matrix2D<double> cost(W, H, 1.0);
    for (int x = 0; x < W; ++x) {
        for (int y = 0; y < H; ++y) {
            cost(x, y) = 1.0 + 3.0 * clip((3 - cc(x, y)) / 2.0, 0.0, 1.0);
        }
    }

    int gcx = static_cast<int>(goal.x / res);
    int gcy = static_cast<int>(goal.y / res);
    gcx = clip_int(gcx, 0, W - 1);
    gcy = clip_int(gcy, 0, H - 1);
    Matrix2D<double> fld = dijkstra(wall, cost, gcx, gcy, res);

    // flow
    Matrix2D<Vec2> flow(W, H, Vec2(0.0, 0.0));
    {
        Matrix2D<double> best = fld;
        Matrix2D<int> nxt_x(W, H, 0), nxt_y(W, H, 0);
        for (int x = 0; x < W; ++x)
            for (int y = 0; y < H; ++y)
                nxt_x(x, y) = x, nxt_y(x, y) = y;

        const int dx[8] = {1,-1,0,0,1,1,-1,-1};
        const int dy[8] = {0,0,1,-1,1,-1,1,-1};
        for (int x = 0; x < W; ++x) {
            for (int y = 0; y < H; ++y) {
                for (int k = 0; k < 8; ++k) {
                    int nx = x + dx[k], ny = y + dy[k];
                    if (!wall.inBounds(nx, ny)) continue;
                    if (fld(nx, ny) < best(x, y)) {
                        best(x, y) = fld(nx, ny);
                        nxt_x(x, y) = nx;
                        nxt_y(x, y) = ny;
                    }
                }
            }
        }
        // two-step lookahead
        Matrix2D<int> tx(W, H, 0), ty(W, H, 0);
        for (int x = 0; x < W; ++x)
            for (int y = 0; y < H; ++y)
                tx(x, y) = nxt_x(x, y), ty(x, y) = nxt_y(x, y);
        for (int rep = 0; rep < 2; ++rep) {
            Matrix2D<int> nx2 = tx, ny2 = ty;
            for (int x = 0; x < W; ++x)
                for (int y = 0; y < H; ++y)
                    nx2(x, y) = tx(tx(x, y), ty(x, y)), ny2(x, y) = ty(tx(x, y), ty(x, y));
            tx = nx2; ty = ny2;
        }
        for (int x = 0; x < W; ++x) {
            for (int y = 0; y < H; ++y) {
                Vec2 v(static_cast<double>(tx(x, y) - x), static_cast<double>(ty(x, y) - y));
                double n = norm(v);
                if (n > 0) flow(x, y) = v / n;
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
    gm.G0 = 1.0;
    gm.n_corners = std::max(0, static_cast<int>(path.size()) - 2);
    gm.size_m = Vec2(W * res, H * res);
    gm.G0 = std::max(gm.geo(cargo), 1.0);
    return gm;
}

// ---------------------------------------------------------------------------
// Curriculum
// ---------------------------------------------------------------------------
Curriculum::Curriculum(int window, double up, double down, double step, double start)
    : window_(window), up_(up), down_(down), step_(step), difficulty_(start) {}

double Curriculum::update(bool success) {
    hist_.push_back(success ? 1.0 : 0.0);
    if ((int)hist_.size() == window_) {
        double sr = 0.0;
        for (double v : hist_) sr += v;
        sr /= window_;
        if (sr >= up_) {
            difficulty_ = std::min(1.0, difficulty_ + step_);
            hist_.clear();
        } else if (sr <= down_) {
            difficulty_ = std::max(0.0, difficulty_ - step_);
            hist_.clear();
        }
    }
    return difficulty_;
}

// ---------------------------------------------------------------------------
// CooperativeTransportEnv
// ---------------------------------------------------------------------------
CooperativeTransportEnv::CooperativeTransportEnv(const EnvConfig& cfg)
    : cfg_(cfg), difficulty_(cfg.map.difficulty), map_gen_(cfg.map, cfg.robot.radius, cfg.cargo.radius) {
    possible_agents_ = {"agent_0", "agent_1"};
    agents_ = possible_agents_;
    std::random_device rd;
    rng_.seed(rd());

    const auto& s = cfg_.sensor;
    ray_off_.resize(s.n_rays);
    for (int i = 0; i < s.n_rays; ++i) {
        double t = (s.n_rays > 1) ? (-0.5 + static_cast<double>(i) / (s.n_rays - 1)) : 0.0;
        ray_off_[i] = (t * s.fov_deg) * M_PI / 180.0;
    }
    int n_steps = static_cast<int>(s.max_range / s.ray_step);
    ray_ts_.resize(n_steps);
    for (int i = 0; i < n_steps; ++i) ray_ts_[i] = (i + 1) * s.ray_step;
}

void CooperativeTransportEnv::reset_physics() {
    auto& m = map_;
    Vec2 perp_vec(-m.start_dir.y, m.start_dir.x);
    std::uniform_real_distribution<double> sgn_dist(0.0, 1.0);
    double sgn = (sgn_dist(rng_) < 0.5) ? 1.0 : -1.0;
    double lat = std::min(0.45, 0.5 * cfg_.map.width_hard / 2.0 + 0.2);
    pos_[0] = m.start_pos + perp_vec * (lat * sgn);
    pos_[1] = m.start_pos - perp_vec * (lat * sgn);

    double base = std::atan2(m.start_dir.y, m.start_dir.x);
    std::uniform_real_distribution<double> yaw_perturb(-0.3, 0.3);
    yaw_[0] = base + yaw_perturb(rng_);
    yaw_[1] = base + yaw_perturb(rng_);

    vel_b_[0] = Vec2(0.0, 0.0);
    vel_b_[1] = Vec2(0.0, 0.0);
    omega_[0] = 0.0;
    omega_[1] = 0.0;
    grip_[0] = false;
    grip_[1] = false;
    cargo_ = m.cargo_pos;
    held_ = false;
    cooldown_ = 0;
    t_ = 0;
    n_drops_ = 0;
    n_grips_ = 0;
    goal_hold_ = 0;
    collisions_ = 0;
    cargo_collisions_ = 0;
    first_hold_t_ = -1;
    phi_ = compute_phi_parts();
    ep_comp_.clear();
    const char* keys[] = {"time","carry","hold","approach","ready","goal","drop","collision",
                          "cargo_collision","sep","formation","failure"};
    for (const char* k : keys) ep_comp_[k] = 0.0;
}

std::unordered_map<std::string, Observation> CooperativeTransportEnv::reset(std::optional<uint64_t> seed,
                                                                              std::optional<double> difficulty) {
    if (seed.has_value()) rng_.seed(seed.value());
    if (difficulty.has_value()) difficulty_ = clip(difficulty.value(), 0.0, 1.0);
    map_ = map_gen_.generate(rng_, difficulty_);
    reset_physics();
    agents_ = possible_agents_;
    std::unordered_map<std::string, Observation> obs;
    for (int i = 0; i < N_AGENTS; ++i)
        obs[possible_agents_[i]] = this->obs(i);
    return obs;
}

Vec2 CooperativeTransportEnv::rotate(const Vec2& v, double angle) {
    double c = std::cos(angle), s = std::sin(angle);
    return Vec2(c * v.x - s * v.y, s * v.x + c * v.y);
}

Vec2 CooperativeTransportEnv::to_body(int i, const Vec2& v) const {
    double c = std::cos(yaw_[i]), s = std::sin(yaw_[i]);
    return Vec2(c * v.x + s * v.y, -s * v.x + c * v.y);
}

int CooperativeTransportEnv::blocked(int i, const Vec2& p) const {
    double r = cfg_.robot.radius;
    if (map_.hits(p, r)) return 1;
    if (norm(p - pos_[1 - i]) < 2 * r) return 2;
    if (!held_ && norm(p - cargo_) < r + cfg_.cargo.radius) return 3;
    if (held_ && map_.hits((p + pos_[1 - i]) * 0.5, cfg_.cargo.radius)) return 4;
    return 0;
}

void CooperativeTransportEnv::move_robot(int i, const std::vector<float>& act,
                                            std::array<bool, N_AGENTS>& wall_hit,
                                            std::array<bool, N_AGENTS>& robot_hit,
                                            bool& cargo_hit) {
    const auto& rc = cfg_.robot;
    double dt = cfg_.dt;
    Vec2 cmd(act[0] * rc.max_v, act[1] * rc.max_v);
    double cmd_omega = act[2] * rc.max_omega;
    vel_b_[i] = vel_b_[i] * (1.0 - rc.vel_smooth) + cmd * rc.vel_smooth;
    omega_[i] = omega_[i] * (1.0 - rc.vel_smooth) + cmd_omega * rc.vel_smooth;
    yaw_[i] += omega_[i] * dt;
    Vec2 vw = rotate(vel_b_[i], yaw_[i]);
    Vec2 new_pos = pos_[i] + vw * dt;
    int code = blocked(i, new_pos);
    if (code == 0) {
        pos_[i] = new_pos;
        return;
    }
    if (code == 1) wall_hit[i] = true;
    else if (code == 2) robot_hit[i] = true;
    else if (code == 4) cargo_hit = true;

    Vec2 cand1(new_pos.x, pos_[i].y);
    if (blocked(i, cand1) == 0) { pos_[i] = cand1; return; }
    Vec2 cand2(pos_[i].x, new_pos.y);
    if (blocked(i, cand2) == 0) { pos_[i] = cand2; return; }
    vel_b_[i] = Vec2(0.0, 0.0);
}

bool CooperativeTransportEnv::in_goal() const {
    return norm(cargo_ - map_.goal_pos) <= cfg_.term.goal_radius;
}

void CooperativeTransportEnv::do_release(bool& ev_drop, bool& ev_success, bool stretch) {
    held_ = false;
    goal_hold_ = 0;
    if (in_goal() && !stretch) {
        ev_success = true;
    } else {
        ev_drop = true;
        n_drops_++;
        cooldown_ = cfg_.cargo.regrip_cooldown;
    }
}

std::pair<std::vector<float>, bool> CooperativeTransportEnv::scan(int i) const {
    const auto& s = cfg_.sensor;
    const auto& m = map_;
    Vec2 p = pos_[i];
    int R = s.n_rays;
    int T = static_cast<int>(s.max_range / s.ray_step);
    std::vector<float> img(R * 5, 0.0f);
    bool cargo_vis = false;

    for (int ri = 0; ri < R; ++ri) {
        double ang = yaw_[i] + ray_off_[ri];
        Vec2 dir(std::cos(ang), std::sin(ang));
        double wall_t = s.max_range;
        for (int ti = 0; ti < T; ++ti) {
            double t = ray_ts_[ti];
            Vec2 pt = p + dir * t;
            int ix = static_cast<int>(pt.x / m.res);
            int iy = static_cast<int>(pt.y / m.res);
            if (!m.wall.inBounds(ix, iy)) { wall_t = t; break; }
            if (m.wall(ix, iy)) { wall_t = t; break; }
        }

        auto circ = [&](Vec2 c, double r) -> double {
            Vec2 rel = c - p;
            double b = dot(dir, rel);
            double disc = b * b - (rel.x * rel.x + rel.y * rel.y - r * r);
            if (disc < 0) return std::numeric_limits<double>::infinity();
            double t = b - std::sqrt(disc);
            if (t > 0 && t < s.max_range) return t;
            return std::numeric_limits<double>::infinity();
        };

        double t_p = circ(pos_[1 - i], cfg_.robot.radius);
        double t_c = circ(cargo_, cfg_.cargo.radius);
        double depth = std::min({wall_t, t_p, t_c});
        bool is_p = std::isfinite(t_p) && t_p <= depth;
        bool is_c = std::isfinite(t_c) && t_c <= depth;
        bool is_w = !(is_p || is_c);
        double t_g = circ(m.goal_pos, cfg_.term.goal_radius);
        bool inside = norm(m.goal_pos - p) < cfg_.term.goal_radius;
        bool goal_seen = (std::isfinite(t_g) && t_g < wall_t) || inside;

        int base = ri * 5;
        img[base + 0] = static_cast<float>(depth / s.max_range);
        img[base + 1] = is_w ? 1.0f : 0.0f;
        img[base + 2] = is_p ? 1.0f : 0.0f;
        img[base + 3] = is_c ? 1.0f : 0.0f;
        img[base + 4] = goal_seen ? 1.0f : 0.0f;
        if (is_c) cargo_vis = true;
    }
    return {img, cargo_vis};
}

Observation CooperativeTransportEnv::obs(int i) const {
    const auto& s = cfg_.sensor;
    const auto& m = map_;
    auto [img, cargo_vis] = scan(i);
    int j = 1 - i;
    Vec2 partner_rel = pos_[j] - pos_[i];
    double pd = norm(partner_rel);
    bool p_avail = pd <= s.comm_range;

    std::vector<float> v;
    v.push_back(static_cast<float>(vel_b_[i].x / cfg_.robot.max_v));
    v.push_back(static_cast<float>(vel_b_[i].y / cfg_.robot.max_v));
    v.push_back(static_cast<float>(omega_[i] / cfg_.robot.max_omega));
    v.push_back(grip_[i] ? 1.0f : 0.0f);

    if (p_avail) {
        Vec2 pr = to_body(i, partner_rel) / s.comm_range;
        double dy = yaw_[j] - yaw_[i];
        v.push_back(static_cast<float>(pr.x));
        v.push_back(static_cast<float>(pr.y));
        v.push_back(static_cast<float>(std::sin(dy)));
        v.push_back(static_cast<float>(std::cos(dy)));
        v.push_back(grip_[j] ? 1.0f : 0.0f);
        v.push_back(1.0f);
    } else {
        for (int k = 0; k < 6; ++k) v.push_back(0.0f);
    }

    double cd = norm(cargo_ - pos_[i]);
    bool cargo_avail = cargo_vis || held_ || cd <= s.near_range;
    if (cargo_avail) {
        Vec2 cr = to_body(i, cargo_ - pos_[i]) / s.max_range;
        v.push_back(static_cast<float>(cr.x));
        v.push_back(static_cast<float>(cr.y));
        v.push_back(1.0f);
    } else {
        v.push_back(0.0f);
        v.push_back(0.0f);
        v.push_back(0.0f);
    }
    v.push_back(held_ ? 1.0f : 0.0f);
    v.push_back(cd <= cfg_.cargo.grip_range ? 1.0f : 0.0f);
    v.push_back(static_cast<float>(n_drops_) / std::max(cfg_.term.max_drops, 1));

    if (s.nav_hint) {
        Vec2 fd = to_body(i, m.flow_dir(pos_[i]));
        v.push_back(static_cast<float>(fd.x));
        v.push_back(static_cast<float>(fd.y));
        v.push_back(static_cast<float>(std::min(m.geo(cargo_) / m.G0, 1.5)));
    } else {
        v.push_back(0.0f);
        v.push_back(0.0f);
        v.push_back(0.0f);
    }
    v.push_back(in_goal() ? 1.0f : 0.0f);
    v.push_back(static_cast<float>(t_) / cfg_.term.max_steps);

    while ((int)v.size() < VEC_DIM) v.push_back(0.0f);
    if ((int)v.size() > VEC_DIM) v.resize(VEC_DIM);

    Observation o;
    o.visual = std::move(img);
    o.vector = std::move(v);
    return o;
}

CooperativeTransportEnv::PhiParts CooperativeTransportEnv::compute_phi_parts(bool force_held) const {
    const auto& rc = cfg_.reward;
    const auto& m = map_;
    PhiParts out;
    out.carry = rc.carry_weight * clip(1.0 - m.geo(cargo_) / m.G0, 0.0, 1.0);
    bool h = held_ || force_held;
    out.hold = rc.hold_weight * (h ? 1.0 : 0.0);
    Vec2 d0 = pos_[0] - cargo_;
    Vec2 d1 = pos_[1] - cargo_;
    double dd0 = std::max(0.0, norm(d0) - 0.8 * cfg_.cargo.grip_range);
    double dd1 = std::max(0.0, norm(d1) - 0.8 * cfg_.cargo.grip_range);
    double factor = h ? 0.0 : 1.0;
    out.approach[0] = rc.approach_weight * (1.0 - std::min(1.0, dd0 / rc.approach_norm)) * factor;
    out.approach[1] = rc.approach_weight * (1.0 - std::min(1.0, dd1 / rc.approach_norm)) * factor;
    double r0 = (norm(pos_[0] - cargo_) <= cfg_.cargo.grip_range && grip_[0] && !h) ? 1.0 : 0.0;
    double r1 = (norm(pos_[1] - cargo_) <= cfg_.cargo.grip_range && grip_[1] && !h) ? 1.0 : 0.0;
    out.ready[0] = rc.ready_weight * r0;
    out.ready[1] = rc.ready_weight * r1;
    return out;
}

std::pair<std::unordered_map<std::string, double>, std::vector<std::map<std::string, double>>>
CooperativeTransportEnv::compute_rewards(bool ev_drop, bool ev_success, bool /*ev_attach*/, bool ev_cargo_hit,
                                          const std::array<bool, N_AGENTS>& wall_hit,
                                          const std::array<bool, N_AGENTS>& robot_hit) {
    const auto& rc = cfg_.reward;
    const auto& cc = cfg_.cargo;
    double g = rc.gamma;
    auto prev = phi_;
    auto next = compute_phi_parts(ev_success);
    phi_ = compute_phi_parts();

    std::map<std::string, double> team;
    const char* keys[] = {"time","carry","hold","approach","ready","goal","drop","collision",
                          "cargo_collision","sep","formation","failure"};
    for (const char* k : keys) team[k] = 0.0;

    team["time"] = rc.time_penalty;
    team["carry"] = g * next.carry - prev.carry;
    team["hold"] = g * next.hold - prev.hold;
    team["goal"] = ev_success ? rc.goal_reward : 0.0;
    team["drop"] = ev_drop ? rc.drop_penalty : 0.0;
    team["failure"] = (!ev_success && n_drops_ >= cfg_.term.max_drops) ? rc.failure_penalty : 0.0;
    team["cargo_collision"] = ev_cargo_hit ? rc.cargo_collision_penalty : 0.0;

    if (held_) {
        double sep = norm(pos_[0] - pos_[1]);
        double soft = rc.sep_soft_frac * cc.max_sep;
        if (sep > soft) {
            team["sep"] = -rc.sep_weight * std::pow((sep - soft) / (cc.max_sep - soft), 2);
        }
        if (rc.formation_enabled) {
            double narrow = clip((rc.narrow_wide - map_.clearance_m(cargo_)) / (rc.narrow_wide - rc.narrow_tight), 0.0, 1.0);
            Vec2 axis = normalize(pos_[1] - pos_[0]);
            Vec2 fd = map_.flow_dir(cargo_);
            double align = std::abs(axis.x * fd.y - axis.y * fd.x);
            team["formation"] = rc.formation_weight * narrow * align;
        }
    }

    double team_total = 0.0;
    for (auto& kv : team) team_total += kv.second;

    std::unordered_map<std::string, double> rewards;
    std::vector<std::map<std::string, double>> comps;
    for (int i = 0; i < N_AGENTS; ++i) {
        std::map<std::string, double> ind;
        for (const char* k : keys) ind[k] = 0.0;
        ind["approach"] = g * next.approach[i] - prev.approach[i];
        ind["ready"] = g * next.ready[i] - prev.ready[i];
        if (wall_hit[i] || robot_hit[i]) ind["collision"] = rc.collision_penalty;
        double ind_total = 0.0;
        for (auto& kv : ind) ind_total += kv.second;
        double total = team_total + rc.individual_scale * ind_total;
        rewards[possible_agents_[i]] = total;
        std::map<std::string, double> c;
        for (const char* k : keys) c[k] = team[k] + rc.individual_scale * ind[k];
        comps.push_back(c);
        for (auto& kv : c) ep_comp_[kv.first] += kv.second / 2.0;
    }
    return {rewards, comps};
}

StepResult CooperativeTransportEnv::step(const std::unordered_map<std::string, std::vector<float>>& actions) {
    const auto& cfg = cfg_;
    std::array<std::vector<float>, N_AGENTS> a;
    for (int i = 0; i < N_AGENTS; ++i) {
        auto it = actions.find(possible_agents_[i]);
        if (it != actions.end()) {
            a[i] = it->second;
            if ((int)a[i].size() < 4) a[i].resize(4, 0.0f);
            for (int k = 0; k < 4; ++k) {
                float lo = (k == 3) ? 0.0f : -1.0f;
                float hi = 1.0f;
                a[i][k] = clip(a[i][k], lo, hi);
            }
        } else {
            a[i] = std::vector<float>(4, 0.0f);
        }
    }

    t_++;
    bool ev_drop = false, ev_success = false, ev_attach = false, ev_cargo_hit = false;
    std::array<bool, N_AGENTS> wall_hit = {false, false};
    std::array<bool, N_AGENTS> robot_hit = {false, false};

    // grip hysteresis
    for (int i = 0; i < N_AGENTS; ++i) {
        if (a[i][3] > cfg.robot.grip_on) grip_[i] = true;
        else if (a[i][3] < cfg.robot.grip_off) grip_[i] = false;
    }

    // move robots (random order)
    std::array<int, N_AGENTS> order = {0, 1};
    if (std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < 0.5)
        std::swap(order[0], order[1]);
    auto prev_pos = pos_;
    for (int idx = 0; idx < N_AGENTS; ++idx) {
        int i = order[idx];
        move_robot(i, a[i], wall_hit, robot_hit, ev_cargo_hit);
    }

    if (held_) {
        Vec2 mid = (pos_[0] + pos_[1]) * 0.5;
        if (map_.hits(mid, cfg.cargo.radius)) {
            pos_ = prev_pos;
            vel_b_[0] = Vec2(0.0, 0.0);
            vel_b_[1] = Vec2(0.0, 0.0);
            ev_cargo_hit = true;
        } else {
            cargo_ = mid;
        }
        if (ev_cargo_hit) cargo_collisions_++;
        if (norm(pos_[0] - pos_[1]) > cfg.cargo.max_sep) {
            do_release(ev_drop, ev_success, true);
        } else if (!grip_[0] || !grip_[1]) {
            do_release(ev_drop, ev_success, false);
        }
    } else if (cooldown_ > 0) {
        cooldown_--;
    }

    if (!held_ && !ev_success && cooldown_ == 0 && grip_[0] && grip_[1]) {
        double d0 = norm(pos_[0] - cargo_);
        double d1 = norm(pos_[1] - cargo_);
        double sep = norm(pos_[0] - pos_[1]);
        Vec2 mid = (pos_[0] + pos_[1]) * 0.5;
        if (d0 <= cfg.cargo.grip_range && d1 <= cfg.cargo.grip_range &&
            sep <= cfg.cargo.max_sep * 0.95 && !map_.hits(mid, cfg.cargo.radius)) {
            held_ = true;
            cargo_ = mid;
            ev_attach = true;
            n_grips_++;
            if (first_hold_t_ < 0) first_hold_t_ = t_;
        }
    }

    if (held_ && cfg.term.auto_release_steps > 0) {
        if (in_goal()) goal_hold_++;
        else goal_hold_ = 0;
        if (goal_hold_ >= cfg.term.auto_release_steps) {
            held_ = false;
            ev_success = true;
        }
    }

    bool any_collision = wall_hit[0] || robot_hit[0] || wall_hit[1] || robot_hit[1];
    if (any_collision) collisions_++;

    bool success = ev_success;
    bool failure = (!success) && (n_drops_ >= cfg.term.max_drops);
    bool terminated = success || failure;
    bool truncated = (!terminated) && (t_ >= cfg.term.max_steps);

    auto [rewards, comps] = compute_rewards(ev_drop, success, ev_attach, ev_cargo_hit, wall_hit, robot_hit);

    StepResult res;
    for (int i = 0; i < N_AGENTS; ++i) {
        res.obs[possible_agents_[i]] = obs(i);
        res.rewards[possible_agents_[i]] = rewards[possible_agents_[i]];
        res.terminated[possible_agents_[i]] = terminated;
        res.truncated[possible_agents_[i]] = truncated;
        Info info;
        info.reward_components = comps[i];
        if (terminated || truncated) {
            info.has_episode = true;
            info.episode.success = success;
            info.episode.steps = t_;
            info.episode.drops = n_drops_;
            info.episode.grips = n_grips_;
            info.episode.collisions = collisions_;
            info.episode.cargo_collisions = cargo_collisions_;
            info.episode.first_hold_t = first_hold_t_;
            info.episode.difficulty = difficulty_;
            info.episode.final_geo_frac = map_.geo(cargo_) / map_.G0;
            info.episode.comp_sum = ep_comp_;
            info.episode.truncated = truncated;
        }
        res.infos[possible_agents_[i]] = info;
    }

    if (terminated || truncated) {
        EpisodeStats stats;
        stats.success = success;
        stats.steps = t_;
        stats.drops = n_drops_;
        stats.grips = n_grips_;
        stats.collisions = collisions_;
        stats.cargo_collisions = cargo_collisions_;
        stats.first_hold_t = first_hold_t_;
        stats.difficulty = difficulty_;
        stats.final_geo_frac = map_.geo(cargo_) / map_.G0;
        stats.comp_sum = ep_comp_;
        stats.truncated = truncated;
        metrics_hist_.push_back(stats);
        agents_.clear();
    }
    return res;
}

std::vector<float> CooperativeTransportEnv::state() const {
    const auto& m = map_;
    Vec2 S = m.size_m;
    std::vector<float> out;
    for (int i = 0; i < N_AGENTS; ++i) {
        out.push_back(static_cast<float>(pos_[i].x / S.x));
        out.push_back(static_cast<float>(pos_[i].y / S.y));
        out.push_back(static_cast<float>(std::sin(yaw_[i])));
        out.push_back(static_cast<float>(std::cos(yaw_[i])));
        out.push_back(static_cast<float>(vel_b_[i].x / cfg_.robot.max_v));
        out.push_back(static_cast<float>(vel_b_[i].y / cfg_.robot.max_v));
        out.push_back(grip_[i] ? 1.0f : 0.0f);
    }
    out.push_back(static_cast<float>(cargo_.x / S.x));
    out.push_back(static_cast<float>(cargo_.y / S.y));
    out.push_back(held_ ? 1.0f : 0.0f);
    out.push_back(static_cast<float>(std::min(m.geo(cargo_) / m.G0, 1.5)));
    out.push_back(static_cast<float>(m.goal_pos.x / S.x));
    out.push_back(static_cast<float>(m.goal_pos.y / S.y));
    out.push_back(static_cast<float>(t_) / cfg_.term.max_steps);
    while ((int)out.size() < STATE_DIM) out.push_back(0.0f);
    if ((int)out.size() > STATE_DIM) out.resize(STATE_DIM);
    return out;
}

CooperativeTransportEnv::Metrics CooperativeTransportEnv::get_metrics() const {
    Metrics m;
    int n = static_cast<int>(metrics_hist_.size());
    if (n == 0) return m;
    m.episodes = n;
    int succ = 0;
    double goal_time = 0.0;
    int goal_count = 0;
    double drops = 0.0, collisions = 0.0, geo = 0.0;
    for (const auto& e : metrics_hist_) {
        if (e.success) { succ++; goal_time += e.steps; goal_count++; }
        drops += e.drops;
        collisions += e.collisions;
        geo += e.final_geo_frac;
    }
    m.success_rate = static_cast<double>(succ) / n;
    m.mean_goal_time = (goal_count > 0) ? goal_time / goal_count : 0.0;
    m.mean_drops = drops / n;
    m.mean_collisions = collisions / n;
    m.mean_final_geo_frac = geo / n;
    return m;
}

// ---------------------------------------------------------------------------
// Render to PPM
// ---------------------------------------------------------------------------
std::vector<uint8_t> CooperativeTransportEnv::render() const {
    if (map_.wall.W == 0) return {};
    const auto& m = map_;
    int ppc = 6;
    int W = m.wall.W;
    int H = m.wall.H;
    int RW = W * ppc;
    int RH = H * ppc;
    std::vector<uint8_t> img(RW * RH * 3, 0);
    auto set_pixel = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        if (x < 0 || x >= RW || y < 0 || y >= RH) return;
        int idx = (y * RW + x) * 3;
        img[idx] = r; img[idx+1] = g; img[idx+2] = b;
    };
    // background
    for (int x = 0; x < RW; ++x) {
        for (int y = 0; y < RH; ++y) {
            int ix = x / ppc;
            int iy = y / ppc;
            if (m.wall(ix, iy)) set_pixel(x, y, 60, 60, 70);
            else set_pixel(x, y, 225, 225, 215);
        }
    }
    auto disc = [&](Vec2 c, double r, uint8_t rr, uint8_t gg, uint8_t bb) {
        int cx = static_cast<int>(c.x / m.res * ppc);
        int cy = static_cast<int>(c.y / m.res * ppc);
        int rad = static_cast<int>(r / m.res * ppc) + 1;
        for (int dx = -rad; dx <= rad; ++dx) {
            for (int dy = -rad; dy <= rad; ++dy) {
                if (dx*dx + dy*dy <= rad*rad)
                    set_pixel(cx + dx, cy + dy, rr, gg, bb);
            }
        }
    };
    disc(m.goal_pos, cfg_.term.goal_radius, 120, 220, 120);
    if (held_) {
        for (int i = 0; i < 2; ++i) {
            int n = std::max(1, static_cast<int>(norm(pos_[i] - cargo_) / 0.05));
            for (int k = 0; k < n; ++k) {
                Vec2 q = cargo_ + (pos_[i] - cargo_) * (static_cast<double>(k) / n);
                disc(q, 0.04, 30, 30, 30);
            }
        }
    }
    disc(cargo_, cfg_.cargo.radius, held_ ? 240 : 230, held_ ? 90 : 160, held_ ? 30 : 40);
    uint8_t colors[2][3] = {{50, 90, 230}, {200, 50, 200}};
    for (int i = 0; i < 2; ++i) {
        disc(pos_[i], cfg_.robot.radius, colors[i][0], colors[i][1], colors[i][2]);
        Vec2 tip = pos_[i] + cfg_.robot.radius * Vec2(std::cos(yaw_[i]), std::sin(yaw_[i]));
        disc(tip, 0.06, 255, 255, 255);
    }
    // flip Y for PPM
    std::vector<uint8_t> out(RW * RH * 3);
    for (int x = 0; x < RW; ++x) {
        for (int y = 0; y < RH; ++y) {
            int src = (y * RW + x) * 3;
            int dst = ((RH - 1 - y) * RW + x) * 3;
            out[dst] = img[src];
            out[dst+1] = img[src+1];
            out[dst+2] = img[src+2];
        }
    }
    return out;
}

void CooperativeTransportEnv::render_to_ppm(const std::string& filename) const {
    auto rgb = render();
    if (rgb.empty()) return;
    const auto& m = map_;
    int ppc = 6;
    int RW = m.wall.W * ppc;
    int RH = m.wall.H * ppc;
    std::ofstream ofs(filename, std::ios::binary);
    ofs << "P6\n" << RW << " " << RH << "\n255\n";
    ofs.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
}

} // namespace coopenv
