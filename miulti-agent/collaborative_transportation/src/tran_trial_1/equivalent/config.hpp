#pragma once
#include "math_utils.hpp"
#include <string>

namespace cm {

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
    bool constellation_enabled = true;
    double constellation_weight = 0.5;
    double constellation_sigma = 0.2;
    double constellation_pair_dist = 0.8;
    double constellation_ell = 0.30;
    bool formation_enabled = false;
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

} // namespace cm
