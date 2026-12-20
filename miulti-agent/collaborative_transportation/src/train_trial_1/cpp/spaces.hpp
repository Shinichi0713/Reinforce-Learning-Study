#pragma once
#include "config.hpp"
#include <Eigen/Core>
#include <vector>
#include <map>
#include <string>
#include <memory>
#include <random>
#include <algorithm>

// ============================================================================
// Simple Box space (like gymnasium.spaces.Box)
// ============================================================================
struct BoxSpace {
    std::vector<double> low;
    std::vector<double> high;
    std::vector<int> shape;

    BoxSpace() = default;
    BoxSpace(const std::vector<double>& l, const std::vector<double>& h, const std::vector<int>& s)
        : low(l), high(h), shape(s) {}
    BoxSpace(double l, double h, const std::vector<int>& s)
        : shape(s) {
        int n = 1;
        for (auto d : s) n *= d;
        low.assign(n, l);
        high.assign(n, h);
    }

    bool contains(const Eigen::VectorXf& x) const {
        if (static_cast<int>(x.size()) != static_cast<int>(low.size())) return false;
        for (int i = 0; i < x.size(); ++i) {
            if (x[i] < static_cast<float>(low[i]) || x[i] > static_cast<float>(high[i])) return false;
        }
        return true;
    }

    Eigen::VectorXf sample(std::mt19937_64& rng) const {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        Eigen::VectorXf x(static_cast<Eigen::Index>(low.size()));
        for (size_t i = 0; i < low.size(); ++i)
            x[static_cast<Eigen::Index>(i)] = static_cast<float>(low[i] + dist(rng) * (high[i] - low[i]));
        return x;
    }
};

// ============================================================================
// Dict space for observations
// ============================================================================
struct DictSpace {
    std::map<std::string, std::shared_ptr<BoxSpace>> spaces;

    bool contains(const std::map<std::string, Eigen::VectorXf>& x) const {
        for (auto& [k, v] : x) {
            auto it = spaces.find(k);
            if (it == spaces.end() || !it->second->contains(v)) return false;
        }
        return true;
    }
};

// ============================================================================
// Observation / Info types
// ============================================================================
struct ObsDict {
    Eigen::MatrixXf visual;   // (n_rays, 5)
    Eigen::VectorXf vector;   // (VEC_DIM,)
};

struct InfoDict {
    std::map<std::string, double> scalars;
    std::map<std::string, EpisodeStats> episodes;
    std::map<std::string, std::unordered_map<std::string, double>> reward_components;
};
