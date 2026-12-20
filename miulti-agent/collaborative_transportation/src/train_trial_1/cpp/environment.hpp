#pragma once
#include "config.hpp"
#include "grid_map.hpp"
#include "spaces.hpp"
#include <random>
#include <algorithm>
#include <numeric>
#include <sstream>
#include <iomanip>
#include <cmath>

// ============================================================================
// Event tracking
// ============================================================================
struct StepEvent {
    bool drop = false;
    bool success = false;
    bool attach = false;
    bool cargo_hit = false;
    std::array<bool, 2> wall_hit = {false, false};
    std::array<bool, 2> robot_hit = {false, false};
};

// ============================================================================
// Episode stats
// ============================================================================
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
    bool truncated = false;
    std::string stage = "C";
    int drops_stretch = 0;
    int drops_release = 0;
    int first_drop_t = -1;
    double held_frac = 0.0;
    double ret = 0.0;
    double ret_disc = 0.0;
    std::unordered_map<std::string, double> comp_sum;
};

// ============================================================================
// Curriculum
// ============================================================================
class StageCurriculum {
public:
    static constexpr const char* STAGES[] = {"A", "B", "C"};

    StageCurriculum(int window = 50, double up = 0.8, double down = 0.3,
                    double diff_step = 0.1, const std::string& start_stage = "A")
        : window_(window), up_(up), down_(down), diff_step_(diff_step) {
        idx_ = 0;
        if (start_stage == "B") idx_ = 1;
        else if (start_stage == "C") idx_ = 2;
        difficulty_ = 0.0;
    }

    std::string stage() const { return STAGES[idx_]; }

    std::unordered_map<std::string, double> options() const {
        return {{"stage", static_cast<double>(stage()[0])}, {"difficulty", difficulty_}};
    }

    std::string level() const {
        return stage() + "_" + std::to_string(static_cast<int>(difficulty_ * 10 + 0.5));
    }

    void update(bool success) {
        hist_.push_back(success ? 1.0 : 0.0);
        if (static_cast<int>(hist_.size()) == window_) {
            double sr = std::accumulate(hist_.begin(), hist_.end(), 0.0) / hist_.size();
            if (sr >= up_) {
                if (idx_ < 2) {
                    ++idx_;
                } else {
                    difficulty_ = std::min(1.0, difficulty_ + diff_step_);
                }
                hist_.clear();
            } else if (sr <= down_ && idx_ == 2) {
                difficulty_ = std::max(0.0, difficulty_ - diff_step_);
                hist_.clear();
            }
        }
    }

private:
    int window_;
    double up_, down_, diff_step_;
    int idx_;
    double difficulty_;
    std::deque<double> hist_;
};

// ============================================================================
// CooperativeTransportEnv
// ============================================================================
class CooperativeTransportEnv {
public:
    EnvConfig cfg;
    std::vector<std::string> possible_agents = {"agent_0", "agent_1"};
    std::vector<std::string> agents;
    double difficulty = 0.0;
    std::string stage = "C";
    std::shared_ptr<GridMap> map_;

    // State
    Eigen::Matrix<double, 2, 2> pos;      // [agent, xy]
    Eigen::Vector2d yaw;
    Eigen::Matrix<double, 2, 3> vel_b;    // [vx_b, vy_b, omega]
    std::array<bool, 2> grip = {false, false};
    std::array<int, 2> off_count = {0, 0};
    Eigen::Vector2d cargo;
    bool held = false;
    int cooldown = 0;
    int t = 0;
    int n_drops = 0;
    int held_steps = 0;
    int n_grips = 0;
    int goal_hold = 0;
    int collisions = 0;
    int cargo_collisions = 0;
    int first_hold_t = -1;
    std::vector<std::pair<int, std::string>> drop_log;
    std::unordered_map<std::string, double> ep_comp;
    std::deque<EpisodeStats> metrics_hist;

    // Precomputed
    Eigen::VectorXd ray_off;
    Eigen::VectorXd ray_ts;

    CooperativeTransportEnv(const EnvConfig& c = EnvConfig())
        : cfg(c), difficulty(c.map.difficulty) {
        double fov_rad = cfg.sensor.fov_deg * M_PI / 180.0;
        ray_off = Eigen::VectorXd::LinSpaced(cfg.sensor.n_rays, -fov_rad / 2.0, fov_rad / 2.0);
        ray_ts = Eigen::VectorXd::LinSpaced(
            static_cast<int>(cfg.sensor.max_range / cfg.sensor.ray_step),
            cfg.sensor.ray_step, cfg.sensor.max_range);
        for (auto& k : REWARD_KEYS) ep_comp[k] = 0.0;
    }

    void set_seed(unsigned seed) {
        rng_.seed(seed);
    }

    // ------------------------------------------------------------------------
    // Spaces
    // ------------------------------------------------------------------------
    DictSpace observation_space() const {
        DictSpace space;
        space.spaces["visual"] = std::make_shared<BoxSpace>(
            std::vector<double>(cfg.sensor.n_rays * 5, 0.0),
            std::vector<double>(cfg.sensor.n_rays * 5, 1.0),
            std::vector<int>{cfg.sensor.n_rays, 5});
        space.spaces["vector"] = std::make_shared<BoxSpace>(
            std::vector<double>(VEC_DIM, -std::numeric_limits<double>::infinity()),
            std::vector<double>(VEC_DIM, std::numeric_limits<double>::infinity()),
            std::vector<int>{VEC_DIM});
        return space;
    }

    BoxSpace action_space() const {
        return BoxSpace({-1, -1, -1, 0}, {1, 1, 1, 1}, {4});
    }

    // ------------------------------------------------------------------------
    // Reset
    // ------------------------------------------------------------------------
    std::pair<std::unordered_map<std::string, ObsDict>, std::unordered_map<std::string, InfoDict>>
    reset(unsigned seed = 0, const std::unordered_map<std::string, double>& options = {}) {
        rng_.seed(seed);
        if (options.count("difficulty")) difficulty = options.at("difficulty");
        if (options.count("stage")) {
            char s = static_cast<char>(options.at("stage"));
            stage = std::string(1, s);
        }

        MapGenerator gen(cfg.map, cfg.robot.radius, cfg.cargo.radius);
        bool simple = (stage == "A" || stage == "B");
        auto gm = std::make_shared<GridMap>(gen.generate(rng_, difficulty, simple));
        map_ = gm;
        agents = possible_agents;

        Eigen::Vector2d perp(-gm->start_dir[1], gm->start_dir[0]);
        double sgn = (std::uniform_real_distribution<double>(0, 1)(rng_) < 0.5) ? 1.0 : -1.0;
        double lat = std::min(0.45, 0.5 * cfg.map.width_hard / 2.0 + 0.2);
        pos.row(0) = gm->start_pos + perp * lat * sgn;
        pos.row(1) = gm->start_pos - perp * lat * sgn;

        double base = std::atan2(gm->start_dir[1], gm->start_dir[0]);
        std::normal_distribution<double> noise(0.0, 0.3);
        yaw[0] = base + noise(rng_);
        yaw[1] = base + noise(rng_);
        vel_b.setZero();
        grip = {false, false};
        off_count = {0, 0};
        cargo = gm->cargo_pos;
        held = false;
        cooldown = 0;
        t = 0;
        n_drops = 0;
        drop_log.clear();
        held_steps = 0;
        n_grips = 0;
        goal_hold = 0;
        collisions = 0;
        cargo_collisions = 0;
        first_hold_t = -1;
        for (auto& k : REWARD_KEYS) ep_comp[k] = 0.0;

        if (stage == "A") {
            double half = cfg.reward.constellation_pair_dist / 2.0;
            pos.row(0) = gm->cargo_pos + perp * half * sgn;
            pos.row(1) = gm->cargo_pos - perp * half * sgn;
            yaw[0] = base + std::normal_distribution<double>(0.0, 0.15)(rng_);
            yaw[1] = base + std::normal_distribution<double>(0.0, 0.15)(rng_);
            grip = {true, true};
            held = true;
            n_grips = 1;
            first_hold_t = 0;
        }

        phi_prev_ = phi_parts();

        std::unordered_map<std::string, ObsDict> obs;
        std::unordered_map<std::string, InfoDict> info;
        for (int i = 0; i < 2; ++i) {
            obs[possible_agents[i]] = get_obs(i);
            info[possible_agents[i]]["difficulty"] = difficulty;
            info[possible_agents[i]]["stage"] = static_cast<double>(stage[0]);
        }
        return {obs, info};
    }

    // ------------------------------------------------------------------------
    // Step
    // ------------------------------------------------------------------------
    struct StepResult {
        std::unordered_map<std::string, ObsDict> obs;
        std::unordered_map<std::string, double> rewards;
        std::unordered_map<std::string, bool> terminated;
        std::unordered_map<std::string, bool> truncated;
        std::unordered_map<std::string, InfoDict> infos;
    };

    StepResult step(const std::unordered_map<std::string, Eigen::Vector4d>& actions) {
        auto lo = action_space().low;
        auto hi = action_space().high;
        Eigen::Matrix<double, 2, 4> a;
        for (int i = 0; i < 2; ++i) {
            auto it = actions.find(possible_agents[i]);
            if (it != actions.end()) {
                for (int j = 0; j < 4; ++j)
                    a(i, j) = std::clamp(it->second[j], lo[j], hi[j]);
            } else {
                a.row(i).setZero();
            }
        }

        ++t;
        StepEvent ev;

        // Grip hysteresis
        for (int i = 0; i < 2; ++i) {
            if (a(i, 3) > cfg.robot.grip_on) {
                grip[i] = true;
                off_count[i] = 0;
            } else if (a(i, 3) < cfg.robot.grip_off) {
                ++off_count[i];
                if (off_count[i] >= cfg.robot.grip_release_patience)
                    grip[i] = false;
            } else {
                off_count[i] = 0;
            }
        }

        // Move robots (random order)
        Eigen::Matrix<double, 2, 2> prev = pos;
        std::array<int, 2> order = {0, 1};
        std::shuffle(order.begin(), order.end(), rng_);
        for (int idx : order) {
            move_robot(idx, a.row(idx), ev);
        }

        // Cargo physics
        if (held) {
            Eigen::Vector2d mid = pos.colwise().mean();
            if (map_->hits(mid, cfg.cargo.radius)) {
                pos = prev;
                vel_b.col(0).setZero();
                vel_b.col(1).setZero();
                ev.cargo_hit = true;
            } else {
                cargo = mid;
            }
            cargo_collisions += ev.cargo_hit ? 1 : 0;
            double sep = (pos.row(0) - pos.row(1)).norm();
            if (sep > cfg.cargo.max_sep) {
                release(ev, true);
            } else if (!grip[0] || !grip[1]) {
                release(ev, false);
            }
        } else if (cooldown > 0) {
            --cooldown;
        }

        // Attach check
        if (!held && !ev.success && cooldown == 0 && grip[0] && grip[1]) {
            double d0 = (pos.row(0) - cargo).norm();
            double d1 = (pos.row(1) - cargo).norm();
            double sep = (pos.row(0) - pos.row(1)).norm();
            Eigen::Vector2d mid = pos.colwise().mean();
            if (d0 <= cfg.cargo.grip_range && d1 <= cfg.cargo.grip_range
                && sep <= cfg.cargo.max_sep * 0.95
                && !map_->hits(mid, cfg.cargo.radius)) {
                held = true;
                cargo = mid;
                ev.attach = true;
                ++n_grips;
                if (first_hold_t < 0) first_hold_t = t;
            }
        }

        // Auto-release
        if (held && cfg.term.auto_release_steps > 0) {
            if (in_goal()) ++goal_hold;
            else goal_hold = 0;
            if (goal_hold >= cfg.term.auto_release_steps) {
                held = false;
                ev.success = true;
            }
        }
        held_steps += held ? 1 : 0;
        bool any_collide = (ev.wall_hit[0] || ev.robot_hit[0] || ev.wall_hit[1] || ev.robot_hit[1]);
        collisions += any_collide ? 1 : 0;

        bool success = ev.success;
        bool failure = (!success) && (n_drops >= cfg.term.max_drops
                         || (ev.drop && stage == "A" && cfg.term.stage_a_drop_terminates));
        bool terminated = success || failure;
        bool truncated = (!terminated) && (t >= cfg.term.max_steps);

        auto [rewards, comps] = compute_rewards(ev, success, failure);
        StepResult res;
        for (int i = 0; i < 2; ++i) {
            res.obs[possible_agents[i]] = get_obs(i);
            res.rewards[possible_agents[i]] = rewards[i];
            res.terminated[possible_agents[i]] = terminated;
            res.truncated[possible_agents[i]] = truncated;
            res.infos[possible_agents[i]]["reward_components"] = comps[i];
        }

        bool done = terminated || truncated;
        if (done) {
            EpisodeStats e;
            e.success = success;
            e.steps = t;
            e.drops = n_drops;
            e.grips = n_grips;
            e.collisions = collisions;
            e.cargo_collisions = cargo_collisions;
            e.first_hold_t = first_hold_t;
            e.difficulty = difficulty;
            e.final_geo_frac = map_->geo(cargo) / map_->G0;
            e.truncated = truncated;
            e.stage = stage;
            e.drops_stretch = 0;
            e.drops_release = 0;
            e.first_drop_t = drop_log.empty() ? -1 : drop_log.front().first;
            e.held_frac = held_steps / std::max(t, 1);
            for (auto& [k, v] : ep_comp) e.comp_sum[k] = v;
            for (auto& [ts, reason] : drop_log) {
                if (reason == "stretch") ++e.drops_stretch;
                else ++e.drops_release;
            }
            metrics_hist.push_back(e);
            for (int i = 0; i < 2; ++i) {
                res.infos[possible_agents[i]]["episode"] = e;
            }
            agents.clear();
        }
        return res;
    }

    // ------------------------------------------------------------------------
    // State vector (CTDE centralized critic)
    // ------------------------------------------------------------------------
    Eigen::VectorXf state_vector() const {
        Eigen::VectorXf s(STATE_DIM);
        int idx = 0;
        auto S = map_->size_m;
        for (int i = 0; i < 2; ++i) {
            s[idx++] = static_cast<float>(pos(i, 0) / S.first);
            s[idx++] = static_cast<float>(pos(i, 1) / S.second);
            s[idx++] = static_cast<float>(std::sin(yaw[i]));
            s[idx++] = static_cast<float>(std::cos(yaw[i]));
            s[idx++] = static_cast<float>(vel_b(i, 0) / cfg.robot.max_v);
            s[idx++] = static_cast<float>(vel_b(i, 1) / cfg.robot.max_v);
            s[idx++] = static_cast<float>(grip[i]);
        }
        s[idx++] = static_cast<float>(cargo[0] / S.first);
        s[idx++] = static_cast<float>(cargo[1] / S.second);
        s[idx++] = static_cast<float>(held);
        s[idx++] = static_cast<float>(std::min(map_->geo(cargo) / map_->G0, 1.5));
        s[idx++] = static_cast<float>(map_->goal_pos[0] / S.first);
        s[idx++] = static_cast<float>(map_->goal_pos[1] / S.second);
        s[idx++] = static_cast<float>(t) / cfg.term.max_steps;
        return s;
    }

    // ------------------------------------------------------------------------
    // Metrics
    // ------------------------------------------------------------------------
    std::unordered_map<std::string, double> get_metrics() const {
        if (metrics_hist.empty()) return {};
        int n = metrics_hist.size();
        int n_succ = 0;
        double mean_steps = 0, mean_drops = 0, mean_coll = 0, mean_geo = 0;
        for (auto& e : metrics_hist) {
            if (e.success) {
                ++n_succ;
                mean_steps += e.steps;
            }
            mean_drops += e.drops;
            mean_coll += e.collisions;
            mean_geo += e.final_geo_frac;
        }
        std::unordered_map<std::string, double> m;
        m["episodes"] = n;
        m["success_rate"] = static_cast<double>(n_succ) / n;
        m["mean_goal_time"] = n_succ > 0 ? mean_steps / n_succ : std::numeric_limits<double>::quiet_NaN();
        m["mean_drops"] = mean_drops / n;
        m["mean_collisions"] = mean_coll / n;
        m["mean_final_geo_frac"] = mean_geo / n;
        return m;
    }

private:
    std::mt19937_64 rng_;
    std::tuple<double, double, Eigen::Vector2d, Eigen::Vector2d, Eigen::Vector2d> phi_prev_;

    bool in_goal() const {
        return (cargo - map_->goal_pos).norm() <= cfg.term.goal_radius;
    }

    int blocked(int i, const Eigen::Vector2d& p) const {
        double r = cfg.robot.radius;
        if (map_->hits(p, r)) return 1;
        if ((p - pos.row(1 - i).transpose()).norm() < 2 * r) return 2;
        if (!held && (p - cargo).norm() < r + cfg.cargo.radius) return 3;
        if (held && map_->hits((p + pos.row(1 - i).transpose()) / 2.0, cfg.cargo.radius)) return 4;
        return 0;
    }

    void move_robot(int i, const Eigen::Vector4d& act, StepEvent& ev) {
        double dt = cfg.dt;
        Eigen::Vector3d cmd;
        cmd[0] = act[0] * cfg.robot.max_v;
        cmd[1] = act[1] * cfg.robot.max_v;
        cmd[2] = act[2] * cfg.robot.max_omega;
        vel_b.row(i) = cfg.robot.vel_smooth * cmd.transpose() + (1.0 - cfg.robot.vel_smooth) * vel_b.row(i);
        yaw[i] += vel_b(i, 2) * dt;
        double c = std::cos(yaw[i]), s = std::sin(yaw[i]);
        Eigen::Vector2d vw;
        vw[0] = c * vel_b(i, 0) - s * vel_b(i, 1);
        vw[1] = s * vel_b(i, 0) + c * vel_b(i, 1);
        Eigen::Vector2d newp = pos.row(i).transpose() + vw * dt;
        int code = blocked(i, newp);
        if (code == 0) {
            pos.row(i) = newp.transpose();
            return;
        }
        if (code == 1) ev.wall_hit[i] = true;
        else if (code == 2) ev.robot_hit[i] = true;
        else if (code == 4) ev.cargo_hit = true;

        std::vector<Eigen::Vector2d> cands = {
            {newp[0], pos(i, 1)},
            {pos(i, 0), newp[1]}
        };
        for (auto& cand : cands) {
            if (blocked(i, cand) == 0) {
                pos.row(i) = cand.transpose();
                return;
            }
        }
        vel_b(i, 0) = 0.0;
        vel_b(i, 1) = 0.0;
    }

    void release(StepEvent& ev, bool stretch) {
        held = false;
        goal_hold = 0;
        if (in_goal() && !stretch) {
            ev.success = true;
        } else {
            ev.drop = true;
            ++n_drops;
            drop_log.push_back({t, stretch ? "stretch" : "release"});
            cooldown = cfg.cargo.regrip_cooldown;
        }
    }

    // ------------------------------------------------------------------------
    // Potential-based reward components
    // ------------------------------------------------------------------------
    std::tuple<double, double, Eigen::Vector2d, Eigen::Vector2d, Eigen::Vector2d>
    phi_parts(bool force_held = false) const {
        auto& rc = cfg.reward;
        auto& m = *map_;
        double carry = rc.carry_weight * std::clamp(1.0 - m.geo(cargo) / m.G0, 0.0, 1.0);
        bool h = held || force_held;
        double hold = rc.hold_weight * (h ? 1.0 : 0.0);
        Eigen::Vector2d d;
        d[0] = (pos.row(0) - cargo.transpose()).norm();
        d[1] = (pos.row(1) - cargo.transpose()).norm();
        Eigen::Vector2d dd = (d.array() - 0.8 * cfg.cargo.grip_range).cwiseMax(0.0);
        Eigen::Vector2d appr = Eigen::Vector2d::Zero();
        if (!h) {
            appr = rc.approach_weight * (1.0 - (dd.array() / rc.approach_norm).cwiseMin(1.0));
        }
        Eigen::Vector2d ready = Eigen::Vector2d::Zero();
        for (int i = 0; i < 2; ++i) {
            if (d[i] <= cfg.cargo.grip_range && grip[i] && !h)
                ready[i] = rc.ready_weight;
        }
        return {carry, hold, appr, ready, constellation_phi(force_held)};
    }

    Eigen::Vector2d constellation_phi(bool force_held = false) const {
        auto& rc = cfg.reward;
        Eigen::Vector2d out = Eigen::Vector2d::Zero();
        if (!rc.constellation_enabled || !(held || force_held)) return out;
        Eigen::Vector2d c = cargo;
        Eigen::Vector2d ax = pos.row(1).transpose() - pos.row(0).transpose();
        double axn = ax.norm();
        if (axn < 1e-6) return out;
        ax /= axn;
        auto fd = map_->flow_dir(c);
        double psi;
        if (fd.norm() > 0.5) {
            psi = std::atan2(fd[1], fd[0]);
        } else {
            psi = std::atan2(std::sin(yaw[0]) + std::sin(yaw[1]),
                             std::cos(yaw[0]) + std::cos(yaw[1]));
        }
        Eigen::Vector2d e1(std::cos(psi), std::sin(psi));
        Eigen::Vector2d e2(-std::sin(psi), std::cos(psi));
        double L = rc.constellation_ell;
        for (int i = 0; i < 2; ++i) {
            Eigen::Vector2d tc = c + ((i == 0) ? -1.0 : 1.0) * (rc.constellation_pair_dist / 2.0) * ax;
            Eigen::Vector2d f(std::cos(yaw[i]), std::sin(yaw[i]));
            Eigen::Vector2d l(-f[1], f[0]);
            Eigen::Vector2d Pi = pos.row(i).transpose();
            Eigen::Vector2d Pf = Pi + L * f;
            Eigen::Vector2d Pl = Pi + L * l;
            Eigen::Vector2d Tc = tc;
            Eigen::Vector2d Tf = tc + L * e1;
            Eigen::Vector2d Tl = tc + L * e2;
            double d_con = ((Pi - Tc).squaredNorm() + (Pf - Tf).squaredNorm() + (Pl - Tl).squaredNorm()) / 3.0;
            out[i] = rc.constellation_weight * std::exp(-d_con / (2.0 * rc.constellation_sigma * rc.constellation_sigma));
        }
        return out;
    }

    // ------------------------------------------------------------------------
    // Reward computation
    // ------------------------------------------------------------------------
    std::pair<std::array<double, 2>, std::array<std::unordered_map<std::string, double>, 2>>
    compute_rewards(const StepEvent& ev, bool success, bool failure) {
        auto& rc = cfg.reward;
        double g = rc.gamma;
        auto [pc, ph, pa, pr, pk] = phi_prev_;
        auto [nc, nh, na, nr, nk] = phi_parts(success);
        phi_prev_ = phi_parts();

        std::unordered_map<std::string, double> team;
        for (auto& k : REWARD_KEYS) team[k] = 0.0;
        team["time"] = rc.time_penalty;
        team["carry"] = g * nc - pc;
        team["hold"] = g * nh - ph;
        team["goal"] = success ? rc.goal_reward : 0.0;
        team["drop"] = ev.drop ? rc.drop_penalty : 0.0;
        team["failure"] = failure ? rc.failure_penalty : 0.0;
        team["cargo_collision"] = ev.cargo_hit ? rc.cargo_collision_penalty : 0.0;

        if (held) {
            double sep = (pos.row(0) - pos.row(1)).norm();
            double soft = rc.sep_soft_frac * cfg.cargo.max_sep;
            if (sep > soft) {
                team["sep"] = -rc.sep_weight * std::pow((sep - soft) / (cfg.cargo.max_sep - soft), 2);
            }
            if (rc.formation_enabled) {
                double narrow = std::clamp((rc.narrow_wide - map_->clearance_m(cargo))
                                           / (rc.narrow_wide - rc.narrow_tight), 0.0, 1.0);
                Eigen::Vector2d axis = pos.row(1).transpose() - pos.row(0).transpose();
                axis.normalize();
                auto fd = map_->flow_dir(cargo);
                double align = std::abs(axis[0] * fd[1] - axis[1] * fd[0]);
                team["formation"] = rc.formation_weight * narrow * align;
            }
        }
        double team_total = 0.0;
        for (auto& [k, v] : team) team_total += v;

        std::array<double, 2> rewards;
        std::array<std::unordered_map<std::string, double>, 2> comps;
        for (int i = 0; i < 2; ++i) {
            std::unordered_map<std::string, double> ind;
            for (auto& k : REWARD_KEYS) ind[k] = 0.0;
            ind["approach"] = g * na[i] - pa[i];
            ind["ready"] = g * nr[i] - pr[i];
            ind["constellation"] = g * nk[i] - pk[i];
            if (ev.wall_hit[i] || ev.robot_hit[i])
                ind["collision"] = rc.collision_penalty;
            double ind_total = 0.0;
            for (auto& [k, v] : ind) ind_total += v;
            ind_total *= rc.individual_scale;
            rewards[i] = team_total + ind_total;
            for (auto& k : REWARD_KEYS) {
                comps[i][k] = team[k] + rc.individual_scale * ind[k];
                ep_comp[k] += comps[i][k] / 2.0;
            }
        }
        return {rewards, comps};
    }

    // ------------------------------------------------------------------------
    // Observation
    // ------------------------------------------------------------------------
    ObsDict get_obs(int i) const {
        auto [img, cargo_vis] = scan(i);
        int j = 1 - i;
        Eigen::Vector2d partner_rel = pos.row(j).transpose() - pos.row(i).transpose();
        double pd = partner_rel.norm();
        bool p_avail = pd <= cfg.sensor.comm_range;

        std::vector<float> v;
        v.reserve(VEC_DIM);
        v.push_back(static_cast<float>(vel_b(i, 0) / cfg.robot.max_v));
        v.push_back(static_cast<float>(vel_b(i, 1) / cfg.robot.max_v));
        v.push_back(static_cast<float>(vel_b(i, 2) / cfg.robot.max_omega));
        v.push_back(grip[i] ? 1.0f : 0.0f);

        if (p_avail) {
            auto pr = to_body(i, partner_rel) / cfg.sensor.comm_range;
            double dy = yaw[j] - yaw[i];
            v.push_back(static_cast<float>(pr[0]));
            v.push_back(static_cast<float>(pr[1]));
            v.push_back(static_cast<float>(std::sin(dy)));
            v.push_back(static_cast<float>(std::cos(dy)));
            v.push_back(grip[j] ? 1.0f : 0.0f);
            v.push_back(1.0f);
        } else {
            for (int k = 0; k < 6; ++k) v.push_back(0.0f);
        }

        double cd = (cargo - pos.row(i).transpose()).norm();
        bool cargo_avail = cargo_vis || held || (cd <= cfg.sensor.near_range);
        if (cargo_avail) {
            auto cr = to_body(i, cargo - pos.row(i).transpose()) / cfg.sensor.max_range;
            v.push_back(static_cast<float>(cr[0]));
            v.push_back(static_cast<float>(cr[1]));
            v.push_back(1.0f);
        } else {
            v.push_back(0.0f);
            v.push_back(0.0f);
            v.push_back(0.0f);
        }
        v.push_back(held ? 1.0f : 0.0f);
        v.push_back(cd <= cfg.cargo.grip_range ? 1.0f : 0.0f);
        v.push_back(static_cast<float>(n_drops) / std::max(cfg.term.max_drops, 1));

        if (cfg.sensor.nav_hint) {
            auto fd = to_body(i, map_->flow_dir(pos.row(i).transpose()).cast<double>());
            v.push_back(static_cast<float>(fd[0]));
            v.push_back(static_cast<float>(fd[1]));
            v.push_back(static_cast<float>(std::min(map_->geo(cargo) / map_->G0, 1.5)));
        } else {
            v.push_back(0.0f);
            v.push_back(0.0f);
            v.push_back(0.0f);
        }
        v.push_back(in_goal() ? 1.0f : 0.0f);
        v.push_back(static_cast<float>(t) / cfg.term.max_steps);

        ObsDict obs;
        obs["visual"] = img;
        obs["vector"] = Eigen::VectorXf::Map(v.data(), static_cast<Eigen::Index>(v.size()));
        return obs;
    }

    Eigen::Vector2d to_body(int i, const Eigen::Vector2d& v) const {
        double c = std::cos(yaw[i]), s = std::sin(yaw[i]);
        return Eigen::Vector2d(c * v[0] + s * v[1], -s * v[0] + c * v[1]);
    }

    std::pair<Eigen::MatrixXf, bool> scan(int i) const {
        auto& s = cfg.sensor;
        auto& m = *map_;
        Eigen::Vector2d p = pos.row(i).transpose();
        int R = s.n_rays;
        int T = ray_ts.size();
        Eigen::MatrixXf img(R, 5);

        bool cargo_seen = false;
        for (int r = 0; r < R; ++r) {
            double ang = yaw[i] + ray_off[r];
            double dx = std::cos(ang), dy = std::sin(ang);
            double wall_t = s.max_range;
            double partner_t = s.max_range;
            double cargo_t = s.max_range;

            for (int ti = 0; ti < T; ++ti) {
                double dist = ray_ts[ti];
                double px = p[0] + dx * dist;
                double py = p[1] + dy * dist;
                int ix = static_cast<int>(px / m.res);
                int iy = static_cast<int>(py / m.res);
                if (ix < 0 || ix >= m.wall.rows() || iy < 0 || iy >= m.wall.cols()) {
                    wall_t = dist;
                    break;
                }
                if (m.wall(ix, iy)) {
                    wall_t = dist;
                    break;
                }
            }

            auto circ_t = [&](const Eigen::Vector2d& c, double rad) -> double {
                Eigen::Vector2d rel = c - p;
                double b = dx * rel[0] + dy * rel[1];
                double disc = b * b - (rel.squaredNorm() - rad * rad);
                if (disc < 0) return s.max_range;
                double tval = b - std::sqrt(disc);
                return (tval > 0 && tval < s.max_range) ? tval : s.max_range;
            };

            partner_t = circ_t(pos.row(1 - i).transpose(), cfg.robot.radius);
            cargo_t = circ_t(cargo, cfg.cargo.radius);

            double depth = std::min({wall_t, partner_t, cargo_t});
            bool is_p = (partner_t <= depth + 1e-6 && partner_t < s.max_range);
            bool is_c = (cargo_t <= depth + 1e-6 && cargo_t < s.max_range);
            bool is_w = !(is_p || is_c);

            double goal_t = circ_t(m.goal_pos, cfg.term.goal_radius);
            bool inside = (m.goal_pos - p).norm() < cfg.term.goal_radius;
            bool goal_seen = (goal_t < wall_t && goal_t < s.max_range) || inside;

            img(r, 0) = static_cast<float>(depth / s.max_range);
            img(r, 1) = is_w ? 1.0f : 0.0f;
            img(r, 2) = is_p ? 1.0f : 0.0f;
            img(r, 3) = is_c ? 1.0f : 0.0f;
            img(r, 4) = goal_seen ? 1.0f : 0.0f;
            if (is_c) cargo_seen = true;
        }
        return {img, cargo_seen};
    }
};
