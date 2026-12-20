#include <iostream>
#include <iomanip>
#include <random>
#include <chrono>
#include "config.hpp"
#include "spaces.hpp"
#include "grid_map.hpp"
#include "environment.hpp"

// ============================================================================
// Simple random policy for testing
// ============================================================================
Eigen::Vector4d random_action(std::mt19937_64& rng, const BoxSpace& space) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    Eigen::Vector4d a;
    a[0] = dist(rng);  // vx
    a[1] = dist(rng);  // vy
    a[2] = dist(rng);  // omega
    a[3] = std::uniform_real_distribution<double>(0.0, 1.0)(rng);  // grip
    // Clip to action space bounds
    a[0] = std::clamp(a[0], space.low[0], space.high[0]);
    a[1] = std::clamp(a[1], space.low[1], space.high[1]);
    a[2] = std::clamp(a[2], space.low[2], space.high[2]);
    a[3] = std::clamp(a[3], space.low[3], space.high[3]);
    return a;
}

// ============================================================================
// Print observation summary
// ============================================================================
void print_obs_summary(const ObsDict& obs, const std::string& agent) {
    std::cout << "  [" << agent << "] visual shape: (" << obs.visual.rows() << ", " << obs.visual.cols() << ")";
    std::cout << " | vector[0:5]: ";
    for (int i = 0; i < std::min(5, static_cast<int>(obs.vector.size())); ++i) {
        std::cout << std::fixed << std::setprecision(3) << obs.vector[i] << " ";
    }
    std::cout << std::endl;
}

// ============================================================================
// Main
// ============================================================================
int main(int argc, char** argv) {
    // Parse arguments
    int episodes = 5;
    double difficulty = 0.5;
    unsigned seed = std::chrono::steady_clock::now().time_since_epoch().count();
    std::string stage = "C";

    if (argc > 1) episodes = std::stoi(argv[1]);
    if (argc > 2) difficulty = std::stod(argv[2]);
    if (argc > 3) seed = static_cast<unsigned>(std::stoul(argv[3]));
    if (argc > 4) stage = argv[4];

    std::cout << "============================================================" << std::endl;
    std::cout << "Cooperative Transport MARL Environment (C++ Port)" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "Episodes:   " << episodes << std::endl;
    std::cout << "Difficulty: " << difficulty << std::endl;
    std::cout << "Seed:       " << seed << std::endl;
    std::cout << "Stage:      " << stage << std::endl;
    std::cout << std::endl;

    // Environment setup
    EnvConfig cfg;
    CooperativeTransportEnv env(cfg);
    env.set_seed(seed);
    std::mt19937_64 rng(seed);

    int total_success = 0;
    double total_steps = 0.0;
    double total_drops = 0.0;
    double total_collisions = 0.0;
    double total_returns[2] = {0.0, 0.0};

    for (int ep = 0; ep < episodes; ++ep) {
        std::cout << "--- Episode " << (ep + 1) << "/" << episodes << " ---" << std::endl;

        std::unordered_map<std::string, double> options;
        options["difficulty"] = difficulty;
        options["stage"] = static_cast<double>(stage[0]);

        auto [obs, info] = env.reset(seed + ep, options);

        // Verify observation space
        auto obs_space = env.observation_space();
        for (auto& [ag, o] : obs) {
            // Basic sanity check
            if (o.visual.rows() != env.cfg.sensor.n_rays || o.visual.cols() != 5) {
                std::cerr << "ERROR: visual observation shape mismatch for " << ag << std::endl;
                return 1;
            }
            if (o.vector.size() != VEC_DIM) {
                std::cerr << "ERROR: vector observation size mismatch for " << ag << std::endl;
                return 1;
            }
            print_obs_summary(o, ag);
        }

        double ep_return[2] = {0.0, 0.0};
        int step_count = 0;

        while (!env.agents.empty()) {
            std::unordered_map<std::string, Eigen::Vector4d> actions;
            for (int i = 0; i < 2; ++i) {
                actions[env.possible_agents[i]] = random_action(rng, env.action_space());
            }

            auto result = env.step(actions);

            for (int i = 0; i < 2; ++i) {
                ep_return[i] += result.rewards.at(env.possible_agents[i]);
            }
            ++step_count;

            if (result.terminated.at("agent_0") || result.truncated.at("agent_0")) {
                auto& e = result.infos.at("agent_0").episodes.at("episode");
                std::cout << "  Result: success=" << (e.success ? "true" : "false")
                          << " steps=" << e.steps
                          << " drops=" << e.drops
                          << " grips=" << e.grips
                          << " collisions=" << e.collisions
                          << " held_frac=" << std::fixed << std::setprecision(2) << e.held_frac
                          << std::endl;
                std::cout << "  Return: agent_0=" << std::setprecision(2) << ep_return[0]
                          << " agent_1=" << ep_return[1] << std::endl;

                total_success += e.success ? 1 : 0;
                total_steps += e.steps;
                total_drops += e.drops;
                total_collisions += e.collisions;
                total_returns[0] += ep_return[0];
                total_returns[1] += ep_return[1];
                break;
            }
        }
    }

    std::cout << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "Summary" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "Success rate:      " << std::fixed << std::setprecision(2)
              << (100.0 * total_success / episodes) << "%" << std::endl;
    std::cout << "Mean steps:        " << (total_steps / episodes) << std::endl;
    std::cout << "Mean drops:        " << (total_drops / episodes) << std::endl;
    std::cout << "Mean collisions:   " << (total_collisions / episodes) << std::endl;
    std::cout << "Mean return (a0):  " << (total_returns[0] / episodes) << std::endl;
    std::cout << "Mean return (a1):  " << (total_returns[1] / episodes) << std::endl;

    // Print metrics if available
    auto metrics = env.get_metrics();
    if (!metrics.empty()) {
        std::cout << std::endl << "Metrics (last " << env.metrics_hist.size() << " episodes):" << std::endl;
        for (auto& [k, v] : metrics) {
            if (std::isnan(v)) continue;
            std::cout << "  " << k << ": " << std::setprecision(3) << v << std::endl;
        }
    }

    return 0;
}
