#pragma once
#include "grid_map.hpp"
#include <memory>
#include "curriculum.hpp"
#include <random>
#include <array>
#include <string>
#include <unordered_map>
#include <vector>
#include <cmath>
#include <cassert>
#include <deque>
#include <algorithm>

namespace cm {

constexpr int VEC_DIM = 21;
constexpr int STATE_DIM = 21;
constexpr int N_AGENTS = 2;

struct Observation {
    FloatArray visual;  // (n_rays, 5)
    std::array<float, VEC_DIM> vector{};
};

struct Action {
    float vx = 0.0f, vy = 0.0f, omega = 0.0f, grip = 0.0f;
};

struct StepResult {
    std::array<Observation, N_AGENTS> obs;
    std::array<double, N_AGENTS> rewards;
    bool terminated = false;
    bool truncated = false;
    struct Info {
        std::unordered_map<std::string, double> reward_components;
        bool episode = false;
        std::unordered_map<std::string, double> episode_stats;
    };
    std::array<Info, N_AGENTS> infos;
};

class CooperativeTransportEnv {
public:
    EnvConfig cfg;

    CooperativeTransportEnv(const EnvConfig& c = EnvConfig{}) : cfg(c) {
        rng_.seed(std::random_device{}());
        map_gen_ = std::make_unique<MapGenerator>(cfg.map, cfg.robot.radius, cfg.cargo.radius);
        const auto& s = cfg.sensor;
        ray_offsets_.resize(s.n_rays);
        double fov_rad = s.fov_deg * M_PI / 180.0;
        for (int i = 0; i < s.n_rays; ++i)
            ray_offsets_[i] = -fov_rad / 2.0 + fov_rad * i / std::max(1, s.n_rays - 1);
        int n_steps = (int)std::ceil(s.max_range / s.ray_step);
        ray_ts_.resize(n_steps);
        for (int i = 0; i < n_steps; ++i) ray_ts_[i] = (i + 1) * s.ray_step;
    }

    void reset(int seed = -1, const StageCurriculum::Options& opts = {"C", 0.0}) {
        if (seed >= 0) rng_.seed(seed);
        difficulty_ = opts.difficulty;
        stage_ = opts.stage;
        map_ = std::make_unique<GridMap>(map_gen_->generate(rng_, difficulty_, stage_ == "A" || stage_ == "B"));
        const auto& m = *map_;
        Vec2 perp(-m.start_dir.y, m.start_dir.x);
        double sgn = (std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < 0.5) ? 1.0 : -1.0;
        double lat = std::min(0.45, 0.5 * cfg.map.width_hard / 2 + 0.2);
        pos_[0] = m.start_pos + perp * lat * sgn;
        pos_[1] = m.start_pos - perp * lat * sgn;
        double base = std::atan2(m.start_dir.y, m.start_dir.x);
        for (int i = 0; i < N_AGENTS; ++i) {
            yaw_[i] = base + std::uniform_real_distribution<double>(-0.3, 0.3)(rng_);
            vel_b_[i] = {0.0, 0.0, 0.0};
            grip_[i] = false;
        }
        cargo_ = m.cargo_pos;
        held_ = false;
        cooldown_ = 0;
        t_ = 0;
        n_drops_ = 0;
        held_steps_ = 0;
        n_grips_ = 0;
        goal_hold_ = 0;
        collisions_ = 0;
        cargo_collisions_ = 0;
        first_hold_t_ = -1;
        if (stage_ == "A") {
            double half = cfg.reward.constellation_pair_dist / 2.0;
            pos_[0] = m.cargo_pos + perp * half * sgn;
            pos_[1] = m.cargo_pos - perp * half * sgn;
            for (int i = 0; i < N_AGENTS; ++i) {
                yaw_[i] = base + std::uniform_real_distribution<double>(-0.15, 0.15)(rng_);
                grip_[i] = true;
            }
            held_ = true;
            n_grips_ = 1;
            first_hold_t_ = 0;
        }
        phi_prev_ = phi_parts();
    }

    StepResult step(const std::array<Action, N_AGENTS>& actions) {
        StepResult result;
        std::array<Action, N_AGENTS> a = actions;
        for (int i = 0; i < N_AGENTS; ++i) {
            a[i].vx = clip(a[i].vx, -1.0f, 1.0f);
            a[i].vy = clip(a[i].vy, -1.0f, 1.0f);
            a[i].omega = clip(a[i].omega, -1.0f, 1.0f);
            a[i].grip = clip(a[i].grip, 0.0f, 1.0f);
        }
        ++t_;
        Event ev;
        // grip hysteresis
        for (int i = 0; i < N_AGENTS; ++i) {
            if (a[i].grip > cfg.robot.grip_on) grip_[i] = true;
            else if (a[i].grip < cfg.robot.grip_off) grip_[i] = false;
        }
        // move
        std::array<Vec2, N_AGENTS> prev = pos_;
        std::array<int, N_AGENTS> order = {0, 1};
        std::shuffle(order.begin(), order.end(), rng_);
        for (int idx = 0; idx < N_AGENTS; ++idx) {
            int i = order[idx];
            move_robot(i, a[i], ev);
        }
        // cargo transport
        if (held_) {
            Vec2 mid = (pos_[0] + pos_[1]) * 0.5;
            if (map_->hits(mid, cfg.cargo.radius)) {
                pos_ = prev;
                for (int i = 0; i < N_AGENTS; ++i) vel_b_[i].x = vel_b_[i].y = 0.0;
                ev.cargo_hit = true;
            } else {
                cargo_ = mid;
            }
            ++cargo_collisions_;
            if (norm(pos_[0] - pos_[1]) > cfg.cargo.max_sep) {
                release(ev, true);
            } else if (!grip_[0] || !grip_[1]) {
                release(ev, false);
            }
        } else if (cooldown_ > 0) {
            --cooldown_;
        }
        // attach
        if (!held_ && !ev.success && cooldown_ == 0 && grip_[0] && grip_[1]) {
            double d0 = norm(pos_[0] - cargo_);
            double d1 = norm(pos_[1] - cargo_);
            double sep = norm(pos_[0] - pos_[1]);
            Vec2 mid = (pos_[0] + pos_[1]) * 0.5;
            if (d0 <= cfg.cargo.grip_range && d1 <= cfg.cargo.grip_range
                && sep <= cfg.cargo.max_sep * 0.95 && !map_->hits(mid, cfg.cargo.radius)) {
                held_ = true;
                cargo_ = mid;
                ev.attach = true;
                ++n_grips_;
                if (first_hold_t_ < 0) first_hold_t_ = t_;
            }
        }
        // auto success
        if (held_ && cfg.term.auto_release_steps > 0) {
            if (in_goal()) ++goal_hold_;
            else goal_hold_ = 0;
            if (goal_hold_ >= cfg.term.auto_release_steps) {
                held_ = false;
                ev.success = true;
            }
        }
        held_steps_ += held_ ? 1 : 0;
        bool any_collision = false;
        for (int i = 0; i < N_AGENTS; ++i)
            if (ev.wall_hit[i] || ev.robot_hit[i]) any_collision = true;
        if (any_collision) ++collisions_;

        bool success = ev.success;
        bool failure = !success && n_drops_ >= cfg.term.max_drops;
        bool terminated = success || failure;
        bool truncated = !terminated && t_ >= cfg.term.max_steps;

        auto rewards_comps = compute_rewards(ev, success, failure);
        for (int i = 0; i < N_AGENTS; ++i) {
            result.obs[i] = observation(i);
            result.rewards[i] = rewards_comps.first[i];
            result.infos[i].reward_components = rewards_comps.second[i];
        }
        result.terminated = terminated;
        result.truncated = truncated;
        if (terminated || truncated) {
            for (int i = 0; i < N_AGENTS; ++i) {
                result.infos[i].episode = true;
                result.infos[i].episode_stats["success"] = success ? 1.0 : 0.0;
                result.infos[i].episode_stats["steps"] = t_;
                result.infos[i].episode_stats["drops"] = n_drops_;
                result.infos[i].episode_stats["grips"] = n_grips_;
                result.infos[i].episode_stats["collisions"] = collisions_;
                result.infos[i].episode_stats["difficulty"] = difficulty_;
                result.infos[i].episode_stats["held_frac"] = held_steps_ / std::max(t_, 1);
            }
        }
        return result;
    }

    std::array<Observation, N_AGENTS> get_obs() const {
        return {observation(0), observation(1)};
    }

    std::array<float, STATE_DIM> global_state() const {
        std::array<float, STATE_DIM> s{};
        Vec2 S = map_->size_m;
        int idx = 0;
        for (int i = 0; i < N_AGENTS; ++i) {
            s[idx++] = (float)(pos_[i].x / S.x);
            s[idx++] = (float)(pos_[i].y / S.y);
            s[idx++] = (float)std::sin(yaw_[i]);
            s[idx++] = (float)std::cos(yaw_[i]);
            s[idx++] = (float)(vel_b_[i].x / cfg.robot.max_v);
            s[idx++] = (float)(vel_b_[i].y / cfg.robot.max_v);
            s[idx++] = (float)(grip_[i] ? 1.0f : 0.0f);
        }
        s[idx++] = (float)(cargo_.x / S.x);
        s[idx++] = (float)(cargo_.y / S.y);
        s[idx++] = held_ ? 1.0f : 0.0f;
        s[idx++] = (float)std::min(map_->geo(cargo_) / map_->G0, 1.5);
        s[idx++] = (float)(map_->goal_pos.x / S.x);
        s[idx++] = (float)(map_->goal_pos.y / S.y);
        s[idx++] = (float)t_ / cfg.term.max_steps;
        return s;
    }

private:
    struct Event {
        bool drop = false, success = false, attach = false, cargo_hit = false;
        std::array<bool, N_AGENTS> wall_hit{false, false};
        std::array<bool, N_AGENTS> robot_hit{false, false};
    };

    struct Vec3 { double x = 0, y = 0, z = 0; };

    std::mt19937_64 rng_;
    std::unique_ptr<MapGenerator> map_gen_;
    std::unique_ptr<GridMap> map_;
    double difficulty_ = 0.0;
    std::string stage_ = "C";
    std::vector<double> ray_offsets_;
    std::vector<double> ray_ts_;

    std::array<Vec2, N_AGENTS> pos_;
    std::array<double, N_AGENTS> yaw_;
    std::array<Vec3, N_AGENTS> vel_b_;
    std::array<bool, N_AGENTS> grip_;
    Vec2 cargo_;
    bool held_ = false;
    int cooldown_ = 0;
    int t_ = 0;
    int n_drops_ = 0;
    int held_steps_ = 0;
    int n_grips_ = 0;
    int goal_hold_ = 0;
    int collisions_ = 0;
    int cargo_collisions_ = 0;
    int first_hold_t_ = -1;

    struct PhiParts {
        double carry = 0, hold = 0;
        std::array<double, N_AGENTS> approach{0,0};
        std::array<double, N_AGENTS> ready{0,0};
        std::array<double, N_AGENTS> constellation{0,0};
    };
    PhiParts phi_prev_;

    bool in_goal() const {
        return norm(cargo_ - map_->goal_pos) <= cfg.term.goal_radius;
    }

    void release(Event& ev, bool stretch) {
        held_ = false;
        goal_hold_ = 0;
        if (in_goal() && !stretch) {
            ev.success = true;
        } else {
            ev.drop = true;
            ++n_drops_;
            cooldown_ = cfg.cargo.regrip_cooldown;
        }
    }

    int blocked(int i, const Vec2& p) const {
        double r = cfg.robot.radius;
        if (map_->hits(p, r)) return 1;
        if (norm(p - pos_[1 - i]) < 2 * r) return 2;
        if (!held_ && norm(p - cargo_) < r + cfg.cargo.radius) return 3;
        if (held_ && map_->hits((p + pos_[1 - i]) * 0.5, cfg.cargo.radius)) return 4;
        return 0;
    }

    void move_robot(int i, const Action& act, Event& ev) {
        const auto& rc = cfg.robot;
        double dt = cfg.dt;
        Vec3 cmd{act.vx * rc.max_v, act.vy * rc.max_v, act.omega * rc.max_omega};
        vel_b_[i].x = rc.vel_smooth * cmd.x + (1.0 - rc.vel_smooth) * vel_b_[i].x;
        vel_b_[i].y = rc.vel_smooth * cmd.y + (1.0 - rc.vel_smooth) * vel_b_[i].y;
        vel_b_[i].z = rc.vel_smooth * cmd.z + (1.0 - rc.vel_smooth) * vel_b_[i].z;
        yaw_[i] += vel_b_[i].z * dt;
        Vec2 vw = rotate(Vec2(vel_b_[i].x, vel_b_[i].y), yaw_[i]);
        Vec2 newp = pos_[i] + vw * dt;
        int code = blocked(i, newp);
        if (code == 0) {
            pos_[i] = newp;
            return;
        }
        if (code == 1) ev.wall_hit[i] = true;
        else if (code == 2) ev.robot_hit[i] = true;
        else if (code == 4) ev.cargo_hit = true;
        Vec2 cand1(newp.x, pos_[i].y);
        Vec2 cand2(pos_[i].x, newp.y);
        if (blocked(i, cand1) == 0) { pos_[i] = cand1; return; }
        if (blocked(i, cand2) == 0) { pos_[i] = cand2; return; }
        vel_b_[i].x = vel_b_[i].y = 0.0;
    }

    PhiParts phi_parts(bool force_held = false) const {
        const auto& rc = cfg.reward;
        const auto& m = *map_;
        PhiParts out;
        out.carry = rc.carry_weight * clip(1.0 - m.geo(cargo_) / m.G0, 0.0, 1.0);
        bool h = held_ || force_held;
        out.hold = rc.hold_weight * (h ? 1.0 : 0.0);
        for (int i = 0; i < N_AGENTS; ++i) {
            double d = norm(pos_[i] - cargo_);
            double dd = std::max(0.0, d - 0.8 * cfg.cargo.grip_range);
            out.approach[i] = rc.approach_weight * (1.0 - std::min(1.0, dd / rc.approach_norm)) * (h ? 0.0 : 1.0);
            out.ready[i] = rc.ready_weight * ((d <= cfg.cargo.grip_range) && grip_[i] && !h ? 1.0 : 0.0);
        }
        out.constellation = constellation_phi(force_held);
        return out;
    }

    std::array<double, N_AGENTS> constellation_phi(bool force_held = false) const {
        const auto& rc = cfg.reward;
        std::array<double, N_AGENTS> out{0.0, 0.0};
        if (!rc.constellation_enabled || !(held_ || force_held)) return out;
        Vec2 c = cargo_;
        Vec2 ax = normalize(pos_[1] - pos_[0]);
        Vec2 fd = map_->flow_dir(c);
        double psi;
        if (norm(fd) > 0.5) {
            psi = std::atan2(fd.y, fd.x);
        } else {
            psi = std::atan2(std::sin(yaw_[0]) + std::sin(yaw_[1]), std::cos(yaw_[0]) + std::cos(yaw_[1]));
        }
        Vec2 e1(std::cos(psi), std::sin(psi));
        Vec2 e2(-std::sin(psi), std::cos(psi));
        double L = rc.constellation_ell;
        for (int i = 0; i < N_AGENTS; ++i) {
            Vec2 tc = c + ((i == 0) ? -1.0 : 1.0) * (rc.constellation_pair_dist / 2.0) * ax;
            Vec2 f(std::cos(yaw_[i]), std::sin(yaw_[i]));
            Vec2 l(-f.y, f.x);
            std::array<Vec2, 3> P = {pos_[i], pos_[i] + f * L, pos_[i] + l * L};
            std::array<Vec2, 3> T = {tc, tc + e1 * L, tc + e2 * L};
            double d_con = 0.0;
            for (int k = 0; k < 3; ++k) d_con += norm2(P[k] - T[k]);
            d_con /= 3.0;
            out[i] = rc.constellation_weight * std::exp(-d_con / (2.0 * rc.constellation_sigma * rc.constellation_sigma));
        }
        return out;
    }

    std::pair<std::array<double, N_AGENTS>, std::array<std::unordered_map<std::string, double>, N_AGENTS>>
    compute_rewards(const Event& ev, bool success, bool failure) {
        const auto& rc = cfg.reward;
        const auto& cc = cfg.cargo;
        double g = rc.gamma;
        auto pc = phi_prev_;
        auto nc = phi_parts(success);
        phi_prev_ = phi_parts();

        std::unordered_map<std::string, double> team;
        team["time"] = rc.time_penalty;
        team["carry"] = g * nc.carry - pc.carry;
        team["hold"] = g * nc.hold - pc.hold;
        team["goal"] = success ? rc.goal_reward : 0.0;
        team["drop"] = ev.drop ? rc.drop_penalty : 0.0;
        team["failure"] = failure ? rc.failure_penalty : 0.0;
        team["cargo_collision"] = ev.cargo_hit ? rc.cargo_collision_penalty : 0.0;
        team["sep"] = 0.0;
        team["formation"] = 0.0;
        if (held_) {
            double sep = norm(pos_[0] - pos_[1]);
            double soft = rc.sep_soft_frac * cc.max_sep;
            if (sep > soft) {
                team["sep"] = -rc.sep_weight * std::pow((sep - soft) / (cc.max_sep - soft), 2.0);
            }
            if (rc.formation_enabled) {
                double narrow = clip((rc.narrow_wide - map_->clearance_m(cargo_)) / (rc.narrow_wide - rc.narrow_tight), 0.0, 1.0);
                Vec2 axis = normalize(pos_[1] - pos_[0]);
                Vec2 fd = map_->flow_dir(cargo_);
                double align = std::abs(axis.x * fd.y - axis.y * fd.x);
                team["formation"] = rc.formation_weight * narrow * align;
            }
        }
        double team_total = 0.0;
        for (const auto& [k, v] : team) team_total += v;

        std::array<double, N_AGENTS> rewards;
        std::array<std::unordered_map<std::string, double>, N_AGENTS> comps;
        for (int i = 0; i < N_AGENTS; ++i) {
            std::unordered_map<std::string, double> ind;
            ind["approach"] = g * nc.approach[i] - pc.approach[i];
            ind["ready"] = g * nc.ready[i] - pc.ready[i];
            ind["constellation"] = g * nc.constellation[i] - pc.constellation[i];
            ind["collision"] = (ev.wall_hit[i] || ev.robot_hit[i]) ? rc.collision_penalty : 0.0;
            double ind_total = 0.0;
            for (const auto& [k, v] : ind) ind_total += v;
            rewards[i] = team_total + rc.individual_scale * ind_total;
            for (const auto& [k, v] : team) comps[i][k] = v;
            for (const auto& [k, v] : ind) comps[i][k] = rc.individual_scale * v;
        }
        return {rewards, comps};
    }

    Observation observation(int i) const {
        const auto& s = cfg.sensor;
        Observation obs;
        obs.visual = FloatArray(s.n_rays, 5, 0.0f);
        bool cargo_vis = false;
        auto [img, cv] = scan(i);
        obs.visual = img;
        cargo_vis = cv;
        int j = 1 - i;
        Vec2 partner_rel = pos_[j] - pos_[i];
        double pd = norm(partner_rel);
        bool p_avail = pd <= s.comm_range;
        std::vector<float> v;
        v.push_back((float)(vel_b_[i].x / cfg.robot.max_v));
        v.push_back((float)(vel_b_[i].y / cfg.robot.max_v));
        v.push_back((float)(vel_b_[i].z / cfg.robot.max_omega));
        v.push_back(grip_[i] ? 1.0f : 0.0f);
        if (p_avail) {
            Vec2 pr = to_body(i, partner_rel) / s.comm_range;
            double dy = yaw_[j] - yaw_[i];
            v.push_back((float)pr.x); v.push_back((float)pr.y);
            v.push_back((float)std::sin(dy)); v.push_back((float)std::cos(dy));
            v.push_back(grip_[j] ? 1.0f : 0.0f); v.push_back(1.0f);
        } else {
            for (int k = 0; k < 6; ++k) v.push_back(0.0f);
        }
        double cd = norm(cargo_ - pos_[i]);
        bool cargo_avail = cargo_vis || held_ || cd <= s.near_range;
        if (cargo_avail) {
            Vec2 cr = to_body(i, cargo_ - pos_[i]) / s.max_range;
            v.push_back((float)cr.x); v.push_back((float)cr.y); v.push_back(1.0f);
        } else {
            v.push_back(0.0f); v.push_back(0.0f); v.push_back(0.0f);
        }
        v.push_back(held_ ? 1.0f : 0.0f);
        v.push_back(cd <= cfg.cargo.grip_range ? 1.0f : 0.0f);
        v.push_back((float)n_drops_ / std::max(cfg.term.max_drops, 1));
        if (s.nav_hint) {
            Vec2 fd = to_body(i, map_->flow_dir(pos_[i]));
            v.push_back((float)fd.x); v.push_back((float)fd.y);
            v.push_back((float)std::min(map_->geo(cargo_) / map_->G0, 1.5));
        } else {
            v.push_back(0.0f); v.push_back(0.0f); v.push_back(0.0f);
        }
        v.push_back(in_goal() ? 1.0f : 0.0f);
        v.push_back((float)t_ / cfg.term.max_steps);
        assert(v.size() == VEC_DIM);
        for (int k = 0; k < VEC_DIM; ++k) obs.vector[k] = v[k];
        return obs;
    }

    Vec2 to_body(int i, const Vec2& v) const {
        double c = std::cos(yaw_[i]), s = std::sin(yaw_[i]);
        return Vec2(c * v.x + s * v.y, -s * v.x + c * v.y);
    }

    std::pair<FloatArray, bool> scan(int i) const {
        const auto& s = cfg.sensor;
        FloatArray img(s.n_rays, 5, 0.0f);
        Vec2 p = pos_[i];
        bool cargo_visible = false;
        for (int ri = 0; ri < s.n_rays; ++ri) {
            double ang = yaw_[i] + ray_offsets_[ri];
            Vec2 dir(std::cos(ang), std::sin(ang));
            double wall_t = s.max_range;
            for (double t : ray_ts_) {
                Vec2 pt = p + dir * t;
                if (map_->hits(pt, 0.01)) { wall_t = t; break; }
            }
            auto circ = [&](const Vec2& c, double r) -> double {
                Vec2 rel = c - p;
                double b = dot(dir, rel);
                double disc = b * b - (norm2(rel) - r * r);
                if (disc < 0) return std::numeric_limits<double>::infinity();
                double t = b - std::sqrt(disc);
                return (t > 0 && t < s.max_range) ? t : std::numeric_limits<double>::infinity();
            };
            double t_p = circ(pos_[1 - i], cfg.robot.radius);
            double t_c = circ(cargo_, cfg.cargo.radius);
            double depth = std::min({wall_t, t_p, t_c});
            bool is_p = std::isfinite(t_p) && t_p <= depth;
            bool is_c = std::isfinite(t_c) && t_c <= depth;
            bool is_w = !is_p && !is_c;
            if (is_c) cargo_visible = true;
            double t_g = circ(map_->goal_pos, cfg.term.goal_radius);
            bool inside = norm(map_->goal_pos - p) < cfg.term.goal_radius;
            bool goal_seen = (std::isfinite(t_g) && t_g < wall_t) || inside;
            img(ri, 0) = (float)(depth / s.max_range);
            img(ri, 1) = is_w ? 1.0f : 0.0f;
            img(ri, 2) = is_p ? 1.0f : 0.0f;
            img(ri, 3) = is_c ? 1.0f : 0.0f;
            img(ri, 4) = goal_seen ? 1.0f : 0.0f;
        }
        return {img, cargo_visible};
    }
};

} // namespace cm
