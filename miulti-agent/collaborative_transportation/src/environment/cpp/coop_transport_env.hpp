#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace coopenv {

// ---------------------------------------------------------------------------
// Vec2
// ---------------------------------------------------------------------------
struct Vec2 {
    double x = 0.0, y = 0.0;

    Vec2() = default;
    Vec2(double _x, double _y) : x(_x), y(_y) {}

    Vec2 operator + (const Vec2& o) const { return Vec2(x + o.x, y + o.y); }
    Vec2 operator - (const Vec2& o) const { return Vec2(x - o.x, y - o.y); }
    Vec2 operator * (double s) const { return Vec2(x * s, y * s); }
    Vec2 operator / (double s) const { return Vec2(x / s, y / s); }
    Vec2& operator += (const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator -= (const Vec2& o) { x -= o.x; y -= o.y; return *this; }
    Vec2& operator *= (double s) { x *= s; y *= s; return *this; }
    Vec2& operator /= (double s) { x /= s; y /= s; return *this; }
};

inline Vec2 operator * (double s, const Vec2& v) { return v * s; }
inline double dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline double norm(const Vec2& v) { return std::sqrt(dot(v, v)); }
inline double norm_sq(const Vec2& v) { return dot(v, v); }
inline Vec2 normalize(const Vec2& v) {
    double n = norm(v);
    if (n < 1e-12) return Vec2(0.0, 0.0);
    return v / n;
}
inline Vec2 perp(const Vec2& v) { return Vec2(-v.y, v.x); }

// ---------------------------------------------------------------------------
// Matrix2D
// ---------------------------------------------------------------------------
template <typename T>
struct Matrix2D {
    int W = 0;
    int H = 0;
    std::vector<T> data;

    Matrix2D() = default;
    Matrix2D(int w, int h, const T& init) : W(w), H(h), data(w * h, init) {}

    inline T& operator()(int x, int y) { return data[x * H + y]; }
    inline const T& operator()(int x, int y) const { return data[x * H + y]; }

    inline bool inBounds(int x, int y) const {
        return x >= 0 && x < W && y >= 0 && y < H;
    }

    void fill(const T& val) { std::fill(data.begin(), data.end(), val); }
};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
struct MapConfig {
    double res = 0.25;
    int lattice_n = 4;
    double spacing = 4.0;
    double margin = 1.5;
    double width_easy = 2.4;
    double width_hard = 1.5;
    int edges_easy = 3;
    int edges_hard = 7;
    int branches_hard = 2;
    int obstacles_hard = 6;
    double difficulty = 0.0;
};

struct RobotConfig {
    double radius = 0.20;
    double max_v = 0.6;
    double max_omega = 2.0;
    double vel_smooth = 0.5;
    double grip_on = 0.6;
    double grip_off = 0.4;
};

struct CargoConfig {
    double radius = 0.25;
    double grip_range = 0.75;
    double max_sep = 1.2;
    int regrip_cooldown = 5;
};

struct SensorConfig {
    int n_rays = 32;
    double fov_deg = 120.0;
    double max_range = 6.0;
    double ray_step = 0.1;
    double near_range = 1.5;
    double comm_range = 6.0;
    bool nav_hint = true;
};

struct RewardConfig {
    double gamma = 0.99;
    double carry_weight = 5.0;
    double hold_weight = 1.0;
    double approach_weight = 0.5;
    double approach_norm = 6.0;
    double ready_weight = 0.2;
    double goal_reward = 10.0;
    double failure_penalty = -2.0;
    double time_penalty = -0.005;
    double drop_penalty = -0.5;
    double collision_penalty = -0.05;
    double cargo_collision_penalty = -0.02;
    double sep_weight = 0.05;
    double sep_soft_frac = 0.8;
    bool formation_enabled = true;
    double formation_weight = 0.02;
    double narrow_wide = 1.0;
    double narrow_tight = 0.65;
    double individual_scale = 1.0;
};

struct TerminationConfig {
    int max_steps = 600;
    int max_drops = 5;
    double goal_radius = 0.7;
    int auto_release_steps = 0;
};

struct EnvConfig {
    double dt = 0.1;
    MapConfig map;
    RobotConfig robot;
    CargoConfig cargo;
    SensorConfig sensor;
    RewardConfig reward;
    TerminationConfig term;
};

// ---------------------------------------------------------------------------
// GridMap
// ---------------------------------------------------------------------------
struct GridMap {
    Matrix2D<char> wall;          // 0:free, 1:wall
    double res = 0.25;
    Vec2 start_pos;
    Vec2 start_dir;
    Vec2 cargo_pos;
    Vec2 goal_pos;
    Matrix2D<int> clear_cells;
    Matrix2D<double> field;       // geodesic distance to goal
    Matrix2D<Vec2> flow;          // lookahead flow direction
    double G0 = 1.0;
    int n_corners = 0;
    Vec2 size_m;

    std::pair<int,int> cell(const Vec2& p) const;
    double geo(const Vec2& p) const;
    Vec2 flow_dir(const Vec2& p) const;
    double clearance_m(const Vec2& p) const;
    bool hits(const Vec2& p, double r) const;
};

// ---------------------------------------------------------------------------
// MapGenerator
// ---------------------------------------------------------------------------
class MapGenerator {
public:
    MapGenerator(const MapConfig& cfg, double robot_r, double cargo_r);
    GridMap generate(std::mt19937_64& rng, double difficulty);

private:
    MapConfig cfg_;
    double robot_r_;
    double cargo_r_;

    std::vector<std::pair<int,int>> walk(std::mt19937_64& rng, int n_edges, double straight_bias);
    static bool passable(const Matrix2D<char>& wall, const Vec2& start, const Vec2& goal, double res);
};

// ---------------------------------------------------------------------------
// Curriculum
// ---------------------------------------------------------------------------
class Curriculum {
public:
    Curriculum(int window = 50, double up = 0.8, double down = 0.3,
               double step = 0.1, double start = 0.0);
    double update(bool success);
    double difficulty() const { return difficulty_; }

private:
    int window_;
    double up_, down_, step_;
    double difficulty_;
    std::deque<double> hist_;
};

// ---------------------------------------------------------------------------
// Observation / Step types
// ---------------------------------------------------------------------------
struct Observation {
    std::vector<float> visual;  // n_rays * 5
    std::vector<float> vector;  // VEC_DIM (21)
};

struct EpisodeStats {
    bool success = false;
    int steps = 0;
    int drops = 0;
    int grips = 0;
    int collisions = 0;
    int cargo_collisions = 0;
    int first_hold_t = -1;
    double difficulty = 0.0;
    double final_geo_frac = 0.0;
    std::map<std::string, double> comp_sum;
    bool truncated = false;
};

struct Info {
    std::map<std::string, double> reward_components;
    bool has_episode = false;
    EpisodeStats episode;
};

struct StepResult {
    std::unordered_map<std::string, Observation> obs;
    std::unordered_map<std::string, double> rewards;
    std::unordered_map<std::string, bool> terminated;
    std::unordered_map<std::string, bool> truncated;
    std::unordered_map<std::string, Info> infos;
};

// ---------------------------------------------------------------------------
// CooperativeTransportEnv
// ---------------------------------------------------------------------------
class CooperativeTransportEnv {
public:
    static constexpr int VEC_DIM = 21;
    static constexpr int STATE_DIM = 21;
    static constexpr int N_AGENTS = 2;

    explicit CooperativeTransportEnv(const EnvConfig& cfg);

    // Reset
    std::unordered_map<std::string, Observation> reset(std::optional<uint64_t> seed = std::nullopt,
                                                          std::optional<double> difficulty = std::nullopt);

    // Step
    StepResult step(const std::unordered_map<std::string, std::vector<float>>& actions);

    // Global state (CTDE central critic)
    std::vector<float> state() const;

    // Metrics
    struct Metrics {
        int episodes = 0;
        double success_rate = 0.0;
        double mean_goal_time = 0.0;
        double mean_drops = 0.0;
        double mean_collisions = 0.0;
        double mean_final_geo_frac = 0.0;
    };
    Metrics get_metrics() const;

    // Render: returns RGB image (H x W x 3) as bytes (row-major, top-to-bottom)
    std::vector<uint8_t> render() const;

    // Save render to PPM file
    void render_to_ppm(const std::string& filename) const;

    const EnvConfig& config() const { return cfg_; }
    double current_difficulty() const { return difficulty_; }

private:
    EnvConfig cfg_;
    double difficulty_;
    std::mt19937_64 rng_;
    MapGenerator map_gen_;

    std::vector<std::string> possible_agents_;
    std::vector<std::string> agents_;

    // State
    GridMap map_;
    std::array<Vec2, N_AGENTS> pos_;
    std::array<double, N_AGENTS> yaw_;
    std::array<Vec2, N_AGENTS> vel_b_;       // (vx_b, vy_b)
    std::array<double, N_AGENTS> omega_;
    std::array<bool, N_AGENTS> grip_;
    Vec2 cargo_;
    bool held_ = false;
    int cooldown_ = 0;
    int t_ = 0;
    int n_drops_ = 0;
    int n_grips_ = 0;
    int goal_hold_ = 0;
    int collisions_ = 0;
    int cargo_collisions_ = 0;
    int first_hold_t_ = -1;

    // Reward potential cache
    struct PhiParts {
        double carry = 0.0;
        double hold = 0.0;
        std::array<double, N_AGENTS> approach{};
        std::array<double, N_AGENTS> ready{};
    };
    PhiParts phi_;
    std::map<std::string, double> ep_comp_;

    std::deque<EpisodeStats> metrics_hist_;

    // Precomputed ray offsets
    std::vector<double> ray_off_;
    std::vector<double> ray_ts_;

    // Internal helpers
    void reset_physics();
    Observation obs(int i) const;
    std::pair<std::vector<float>, bool> scan(int i) const;
    Vec2 to_body(int i, const Vec2& v) const;

    int blocked(int i, const Vec2& p) const;
    void move_robot(int i, const std::vector<float>& act,
                     std::array<bool, N_AGENTS>& wall_hit,
                     std::array<bool, N_AGENTS>& robot_hit,
                     bool& cargo_hit);
    bool in_goal() const;
    void do_release(bool& ev_drop, bool& ev_success, bool stretch);

    PhiParts compute_phi_parts(bool force_held = false) const;
    std::pair<std::unordered_map<std::string, double>, std::vector<std::map<std::string, double>>>
    compute_rewards(bool ev_drop, bool ev_success, bool ev_attach, bool ev_cargo_hit,
                    const std::array<bool, N_AGENTS>& wall_hit,
                    const std::array<bool, N_AGENTS>& robot_hit);

    static Vec2 rotate(const Vec2& v, double angle);
};

} // namespace coopenv
