// ============================================================================
// TROLL (Trust Regions improve Reinforcement Learning for Large Language Models)
// C++ Reference Implementation
//
// Translated from the Python reference (troll_numpy_core.py, troll_loss_compare.py,
// troll_gradient_sweep.py) preserving all numerical semantics.
//
// Build: g++ -std=c++17 -O2 -o troll_cpp troll_cpp.cpp
// Run  : ./troll_cpp
// ============================================================================

#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <cassert>
#include <string>
#include <cstring>
#include <functional>

using std::vector;
using std::cout;
using std::cerr;
using std::endl;
using std::string;

// ============================================================================
// Utility: 2D tensor view [batch, vocab] stored as flat vector
// ============================================================================
struct Tensor2D {
    size_t B; // batch
    size_t V; // vocab / last dim
    vector<double> data;

    Tensor2D(size_t b=0, size_t v=0) : B(b), V(v), data(b*v, 0.0) {}

    inline double& operator()(size_t i, size_t j) { return data[i*V + j]; }
    inline const double& operator()(size_t i, size_t j) const { return data[i*V + j]; }
    inline double* row_ptr(size_t i) { return &data[i*V]; }
    inline const double* row_ptr(size_t i) const { return &data[i*V]; }
};

struct Tensor1D {
    size_t N;
    vector<double> data;
    Tensor1D(size_t n=0) : N(n), data(n, 0.0) {}
    inline double& operator()(size_t i) { return data[i]; }
    inline const double& operator()(size_t i) const { return data[i]; }
};

// ============================================================================
// log_softmax along last axis (identical to scipy/numpy log_softmax axis=-1)
// ============================================================================
void log_softmax(const Tensor2D& src, Tensor2D& dst) {
    assert(src.B == dst.B && src.V == dst.V);
    for (size_t b = 0; b < src.B; ++b) {
        double max_val = src(b, 0);
        for (size_t v = 1; v < src.V; ++v) {
            if (src(b, v) > max_val) max_val = src(b, v);
        }
        double sum_exp = 0.0;
        for (size_t v = 0; v < src.V; ++v) {
            sum_exp += std::exp(src(b, v) - max_val);
        }
        double lse = std::log(sum_exp) + max_val;
        for (size_t v = 0; v < src.V; ++v) {
            dst(b, v) = src(b, v) - lse;
        }
    }
}

// ============================================================================
// sparsify: keep top-K tokens by old-policy probability + "rest" bucket
// Returns: old_lp_sparse [B, K+1], new_lp_sparse [B, K+1], top_idx [B, K]
// ============================================================================
struct SparsifyResult {
    Tensor2D old_lp_sparse;
    Tensor2D new_lp_sparse;
    vector<vector<int>> top_idx; // [B][K]
    size_t K; // actual K used (may be < requested top_k)
};

SparsifyResult sparsify(
    const Tensor2D& old_logits,
    const Tensor2D& new_logits,
    int top_k = 64,
    double mass_threshold = 1e-5)
{
    size_t B = old_logits.B;
    size_t V = old_logits.V;

    // Compute full log-probs
    Tensor2D old_lp_full(B, V);
    Tensor2D new_lp_full(B, V);
    log_softmax(old_logits, old_lp_full);
    log_softmax(new_logits, new_lp_full);

    // old probabilities
    Tensor2D old_p_full(B, V);
    for (size_t i = 0; i < B*V; ++i) old_p_full.data[i] = std::exp(old_lp_full.data[i]);

    vector<vector<int>> top_idx_per_batch(B);
    size_t global_k = 1;

    for (size_t b = 0; b < B; ++b) {
        // argsort descending by old_p
        vector<int> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b2) {
            return old_p_full(b, a) > old_p_full(b, b2);
        });

        // cumulative mass
        double cum = 0.0;
        int k = 0;
        for (; k < (int)V && k < top_k; ++k) {
            cum += old_p_full(b, idx[k]);
            if (cum >= (1.0 - mass_threshold)) {
                ++k;
                break;
            }
        }
        if (k == 0) k = 1;
        top_idx_per_batch[b].assign(idx.begin(), idx.begin() + k);
        if ((size_t)k > global_k) global_k = k;
    }

    // Build sparse tensors with actual K = global_k (+1 for rest)
    size_t K = global_k;
    Tensor2D old_lp_sparse(B, K + 1);
    Tensor2D new_lp_sparse(B, K + 1);

    for (size_t b = 0; b < B; ++b) {
        const vector<int>& idxs = top_idx_per_batch[b];
        size_t k_local = idxs.size();
        double old_top_sum = 0.0;
        double new_top_sum = 0.0;
        for (size_t j = 0; j < k_local; ++j) {
            int vocab_idx = idxs[j];
            old_lp_sparse(b, j) = old_lp_full(b, vocab_idx);
            new_lp_sparse(b, j) = new_lp_full(b, vocab_idx);
            old_top_sum += std::exp(old_lp_sparse(b, j));
            new_top_sum += std::exp(new_lp_sparse(b, j));
        }
        // Pad remaining slots with log(0) approximations (will have zero prob mass)
        for (size_t j = k_local; j < K; ++j) {
            old_lp_sparse(b, j) = -1e12;
            new_lp_sparse(b, j) = -1e12;
        }
        double old_rest = std::max(1.0 - old_top_sum, 1e-12);
        double new_rest = std::max(1.0 - new_top_sum, 1e-12);
        old_lp_sparse(b, K) = std::log(old_rest);
        new_lp_sparse(b, K) = std::log(new_rest);
    }

    // Normalize top_idx to size K (pad with -1)
    for (size_t b = 0; b < B; ++b) {
        while (top_idx_per_batch[b].size() < K) top_idx_per_batch[b].push_back(-1);
    }

    return {old_lp_sparse, new_lp_sparse, top_idx_per_batch, K};
}

// ============================================================================
// _kl_at_eta: KL(pi_eta || old) and log(pi_eta)
//   combined = (eta * old_lp + new_lp) / (eta + 1)
//   pi_eta = softmax(combined)
// ============================================================================
struct KLEtaResult {
    Tensor1D kl;      // [B]
    Tensor2D log_pi;  // [B, K+1]
};

KLEtaResult _kl_at_eta(
    const Tensor1D& eta,
    const Tensor2D& old_lp,
    const Tensor2D& new_lp)
{
    size_t B = old_lp.B;
    size_t K1 = old_lp.V; // K+1
    Tensor1D kl(B);
    Tensor2D log_pi(B, K1);

    for (size_t b = 0; b < B; ++b) {
        double et = eta(b);
        double max_val = -1e300;
        for (size_t v = 0; v < K1; ++v) {
            double combined = (et * old_lp(b, v) + new_lp(b, v)) / (et + 1.0);
            if (combined > max_val) max_val = combined;
        }
        double sum_exp = 0.0;
        for (size_t v = 0; v < K1; ++v) {
            double combined = (et * old_lp(b, v) + new_lp(b, v)) / (et + 1.0);
            sum_exp += std::exp(combined - max_val);
        }
        double lse = std::log(sum_exp) + max_val;
        double kl_val = 0.0;
        for (size_t v = 0; v < K1; ++v) {
            double combined = (et * old_lp(b, v) + new_lp(b, v)) / (et + 1.0);
            log_pi(b, v) = combined - lse;
            kl_val += std::exp(log_pi(b, v)) * (log_pi(b, v) - old_lp(b, v));
        }
        kl(b) = kl_val;
    }
    return {kl, log_pi};
}

// ============================================================================
// project: solve trust-region projection via bisection on eta*
//   argmin_pi KL(pi || new)  s.t. KL(pi || old) <= epsilon
// ============================================================================
struct ProjectResult {
    Tensor2D log_pi;   // [B, K+1]
    Tensor1D eta_star; // [B]
    Tensor1D kl_final; // [B]
};

ProjectResult project(
    const Tensor2D& old_lp,
    const Tensor2D& new_lp,
    double epsilon = 0.05,
    int bisection_iters = 60,
    int max_expand = 40)
{
    size_t B = old_lp.B;
    size_t K1 = old_lp.V;
    Tensor1D eta_star(B);
    Tensor2D log_pi_star(B, K1);

    // eta = 0 case
    Tensor1D eta_zero(B);
    for (size_t b = 0; b < B; ++b) eta_zero(b) = 0.0;
    auto kl0_res = _kl_at_eta(eta_zero, old_lp, new_lp);
    Tensor1D& kl0 = kl0_res.kl;
    Tensor2D& log_pi0 = kl0_res.log_pi;

    vector<char> needs(B, 0);
    for (size_t b = 0; b < B; ++b) {
        needs[b] = (kl0(b) > epsilon) ? 1 : 0;
    }

    // Copy no-projection case
    for (size_t i = 0; i < B*K1; ++i) log_pi_star.data[i] = log_pi0.data[i];

    // Bisection for those needing projection
    Tensor1D lo(B), hi(B);
    for (size_t b = 0; b < B; ++b) { lo(b) = 0.0; hi(b) = 1.0; }

    // Expand hi until KL <= epsilon
    for (int step = 0; step < max_expand; ++step) {
        auto kl_hi_res = _kl_at_eta(hi, old_lp, new_lp);
        bool any = false;
        for (size_t b = 0; b < B; ++b) {
            if (needs[b] && kl_hi_res.kl(b) > epsilon) {
                hi(b) *= 2.0;
                any = true;
            }
        }
        if (!any) break;
    }

    for (int step = 0; step < bisection_iters; ++step) {
        Tensor1D mid(B);
        for (size_t b = 0; b < B; ++b) mid(b) = (lo(b) + hi(b)) * 0.5;
        auto kl_mid_res = _kl_at_eta(mid, old_lp, new_lp);
        for (size_t b = 0; b < B; ++b) {
            if (!needs[b]) continue;
            if (kl_mid_res.kl(b) > epsilon) {
                lo(b) = mid(b); // eta too small
            } else {
                hi(b) = mid(b); // eta sufficient
            }
        }
    }

    Tensor1D eta_final(B);
    for (size_t b = 0; b < B; ++b) eta_final(b) = (lo(b) + hi(b)) * 0.5;

    auto proj_res = _kl_at_eta(eta_final, old_lp, new_lp);
    for (size_t b = 0; b < B; ++b) {
        if (needs[b]) {
            eta_star(b) = eta_final(b);
            for (size_t v = 0; v < K1; ++v) {
                log_pi_star(b, v) = proj_res.log_pi(b, v);
            }
        }
    }

    auto kl_final_res = _kl_at_eta(eta_star, old_lp, new_lp);
    return {log_pi_star, eta_star, kl_final_res.kl};
}

// ============================================================================
// TROLL objective (single token, batch supported)
// ============================================================================
struct TROLLObjResult {
    Tensor1D objective; // [B]
    Tensor1D ratios;    // [B]
    Tensor1D kl_final;  // [B]
};

TROLLObjResult troll_objective(
    const Tensor2D& old_logits,
    const Tensor2D& new_logits,
    const vector<int>& action_idx, // [B]
    const Tensor1D& advantage,      // [B]
    double epsilon = 0.05,
    double alpha = 1.0,
    int top_k = 64,
    double mass_threshold = 1e-5)
{
    size_t B = old_logits.B;
    auto sp = sparsify(old_logits, new_logits, top_k, mass_threshold);

    auto proj_res = project(sp.old_lp_sparse, sp.new_lp_sparse, epsilon);
    Tensor2D& log_pi = proj_res.log_pi;

    // Compute full old log-prob for the action
    Tensor2D old_lp_full(B, old_logits.V);
    log_softmax(old_logits, old_lp_full);

    Tensor1D ratios(B);
    for (size_t b = 0; b < B; ++b) {
        double old_lp_action = old_lp_full(b, action_idx[b]);
        // Search if action is in top_idx
        int pos = -1;
        for (size_t j = 0; j < sp.K; ++j) {
            if (sp.top_idx[b][j] == action_idx[b]) { pos = (int)j; break; }
        }
        double pi_lp_action;
        if (pos >= 0) {
            pi_lp_action = log_pi(b, pos);
        } else {
            // Approximate via rest bucket ratio
            double old_rest_lp = sp.old_lp_sparse(b, sp.K);
            double pi_rest_lp = log_pi(b, sp.K);
            pi_lp_action = old_lp_action + (pi_rest_lp - old_rest_lp);
        }
        ratios(b) = std::exp(pi_lp_action - old_lp_action);
    }

    // IS objective
    Tensor1D objective(B);
    for (size_t b = 0; b < B; ++b) {
        objective(b) = ratios(b) * advantage(b);
    }

    // KL regression: KL(new || stopgrad(pi))
    // new_p_sparse * (new_lp_sparse - log_pi)
    for (size_t b = 0; b < B; ++b) {
        double kl_reg = 0.0;
        for (size_t v = 0; v < sp.new_lp_sparse.V; ++v) {
            double new_p = std::exp(sp.new_lp_sparse(b, v));
            kl_reg += new_p * (sp.new_lp_sparse(b, v) - log_pi(b, v));
        }
        objective(b) -= alpha * kl_reg;
    }

    return {objective, ratios, proj_res.kl_final};
}

// ============================================================================
// PPO clip objective (single token, batch supported)
// ============================================================================
struct PPOObjResult {
    Tensor1D objective; // [B]
    Tensor1D ratios;    // [B]
};

PPOObjResult ppo_clip_objective(
    const Tensor2D& old_logits,
    const Tensor2D& new_logits,
    const vector<int>& action_idx,
    const Tensor1D& advantage,
    double clip_eps = 0.2)
{
    size_t B = old_logits.B;
    Tensor2D old_lp_full(B, old_logits.V);
    Tensor2D new_lp_full(B, new_logits.V);
    log_softmax(old_logits, old_lp_full);
    log_softmax(new_logits, new_lp_full);

    Tensor1D objective(B);
    Tensor1D ratios(B);
    for (size_t b = 0; b < B; ++b) {
        double old_lp = old_lp_full(b, action_idx[b]);
        double new_lp = new_lp_full(b, action_idx[b]);
        double ratio = std::exp(new_lp - old_lp);
        ratios(b) = ratio;
        double unclipped = ratio * advantage(b);
        double clipped = std::max(1.0 - clip_eps, std::min(ratio, 1.0 + clip_eps)) * advantage(b);
        objective(b) = std::min(unclipped, clipped);
    }
    return {objective, ratios};
}

// ============================================================================
// Finite difference gradient (central difference) - templated version
// ============================================================================
template<typename Func>
double finite_diff_grad(Func f, const vector<double>& x_row, int idx, double h = 1e-3) {
    vector<double> x_plus = x_row;
    vector<double> x_minus = x_row;
    x_plus[idx] += h;
    x_minus[idx] -= h;
    return (f(x_plus) - f(x_minus)) / (2.0 * h);
}

// Helper: wrap a scalar-returning function that expects [1, V] shaped Tensor2D
// into a function taking vector<double> of size V.
template<typename Func>
double finite_diff_grad_tensor2d(Func f_tensor, const vector<double>& x_row, int idx, double h = 1e-3) {
    auto wrapper = [&](const vector<double>& xv) -> double {
        Tensor2D t(1, xv.size());
        std::copy(xv.begin(), xv.end(), t.data.begin());
        return f_tensor(t);
    };
    return finite_diff_grad(wrapper, x_row, idx, h);
}

// ============================================================================
// Demo 1: Gradient Sweep (matches troll_gradient_sweep.py)
// ============================================================================
void demo_gradient_sweep() {
    cout << "============================================================" << endl;
    cout << "DEMO 1: Gradient Sweep (matches troll_gradient_sweep.py)" << endl;
    cout << "============================================================" << endl;

    std::mt19937_64 rng(7);
    std::normal_distribution<double> dist(0.0, 1.0);

    size_t V = 1000;
    size_t batch = 1;
    int action_idx = 5;
    double advantage = 1.0;

    Tensor2D old_logits(batch, V);
    for (size_t i = 0; i < V; ++i) old_logits(0, i) = dist(rng);

    cout << std::setw(6) << "t" << " | "
         << std::setw(10) << "ratio r" << " | "
         << std::setw(12) << "PPO grad" << " | "
         << std::setw(12) << "TROLL grad" << " | "
         << "note" << endl;
    cout << string(70, '-') << endl;

    int num_steps = 25;
    double t_max = 6.0;
    for (int step = 0; step < num_steps; ++step) {
        double t = step * t_max / (num_steps - 1);
        Tensor2D new_logits(batch, V);
        for (size_t i = 0; i < V; ++i) new_logits(0, i) = old_logits(0, i);
        new_logits(0, action_idx) += t;

        // PPO ratio
        Tensor1D adv_t(1); adv_t(0) = advantage;
        auto ppo_res = ppo_clip_objective(old_logits, new_logits, {action_idx}, adv_t, 0.2);
        double ratio = ppo_res.ratios(0);

        // PPO grad
        auto ppo_f = [&](const Tensor2D& logits) -> double {
            auto res = ppo_clip_objective(old_logits, logits, {action_idx}, adv_t, 0.2);
            return res.objective(0);
        };
        double grad_ppo = finite_diff_grad_tensor2d(ppo_f,
            vector<double>(new_logits.data.begin(), new_logits.data.end()),
            action_idx, 1e-3);

        // TROLL grad
        auto troll_f = [&](const Tensor2D& logits) -> double {
            auto res = troll_objective(old_logits, logits, {action_idx}, adv_t, 0.05, 1.0, 64, 1e-5);
            return res.objective(0);
        };
        double grad_troll = finite_diff_grad_tensor2d(troll_f,
            vector<double>(new_logits.data.begin(), new_logits.data.end()),
            action_idx, 1e-3);

        string note = "";
        if (ratio > 1.2) note = "<- PPO clip range exceeded (r>1.2)";
        cout << std::fixed << std::setprecision(2)
             << std::setw(6) << t << " | "
             << std::setw(10) << ratio << " | "
             << std::setw(12) << grad_ppo << " | "
             << std::setw(12) << grad_troll << " | "
             << note << endl;
    }
}

// ============================================================================
// Demo 2: Loss Comparison (matches troll_loss_compare.py main)
// ============================================================================
void demo_loss_compare() {
    cout << endl << "============================================================" << endl;
    cout << "DEMO 2: Loss Comparison (matches troll_loss_compare.py)" << endl;
    cout << "============================================================" << endl;

    std::mt19937_64 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);

    size_t V = 1000;
    size_t batch = 1;
    int action_idx_val = 5;
    double advantage = 1.0;

    Tensor2D old_logits(batch, V);
    for (size_t i = 0; i < V; ++i) old_logits(0, i) = dist(rng);

    // Case 1: large shift
    Tensor2D new_logits_large(batch, V);
    for (size_t i = 0; i < V; ++i) new_logits_large(0, i) = old_logits(0, i) + dist(rng) * 4.0;

    Tensor1D adv_t(1); adv_t(0) = advantage;
    auto ppo_large = ppo_clip_objective(old_logits, new_logits_large, {action_idx_val}, adv_t, 0.2);
    auto troll_large = troll_objective(old_logits, new_logits_large, {action_idx_val}, adv_t, 0.05, 1.0, 64, 1e-5);

    cout << "[Large shift] PPO importance ratio r = " << std::fixed << std::setprecision(4)
         << ppo_large.ratios(0) << " (clip range [0.8, 1.2])" << endl;

    auto ppo_f_large = [&](const Tensor2D& logits) -> double {
        auto res = ppo_clip_objective(old_logits, logits, {action_idx_val}, adv_t, 0.2);
        return res.objective(0);
    };
    auto troll_f_large = [&](const Tensor2D& logits) -> double {
        auto res = troll_objective(old_logits, logits, {action_idx_val}, adv_t, 0.05, 1.0, 64, 1e-5);
        return res.objective(0);
    };

    double grad_ppo_large = finite_diff_grad_tensor2d(ppo_f_large,
        vector<double>(new_logits_large.data.begin(), new_logits_large.data.end()),
        action_idx_val, 1e-3);
    double grad_troll_large = finite_diff_grad_tensor2d(troll_f_large,
        vector<double>(new_logits_large.data.begin(), new_logits_large.data.end()),
        action_idx_val, 1e-3);

    cout << "  PPO clip objective gradient (target token logit): " << grad_ppo_large << endl;
    cout << "  TROLL objective gradient     (target token logit): " << grad_troll_large << endl;
    if (std::abs(grad_ppo_large) < 1e-8 && std::abs(grad_troll_large) > 1e-8) {
        cout << "  -> PPO gradient is zero (clipped). TROLL retains non-zero gradient." << endl;
    } else {
        cout << "  -> Both have gradients (possibly unclipped in this setting)." << endl;
    }

    // Case 2: small shift
    Tensor2D new_logits_small(batch, V);
    for (size_t i = 0; i < V; ++i) new_logits_small(0, i) = old_logits(0, i) + dist(rng) * 0.01;

    auto ppo_small = ppo_clip_objective(old_logits, new_logits_small, {action_idx_val}, adv_t, 0.2);
    auto troll_small = troll_objective(old_logits, new_logits_small, {action_idx_val}, adv_t, 0.05, 1.0, 64, 1e-5);

    cout << endl << "[Small shift] PPO importance ratio r = " << ppo_small.ratios(0)
         << " (within clip range)" << endl;

    auto ppo_f_small = [&](const Tensor2D& logits) -> double {
        auto res = ppo_clip_objective(old_logits, logits, {action_idx_val}, adv_t, 0.2);
        return res.objective(0);
    };
    auto troll_f_small = [&](const Tensor2D& logits) -> double {
        auto res = troll_objective(old_logits, logits, {action_idx_val}, adv_t, 0.05, 1.0, 64, 1e-5);
        return res.objective(0);
    };

    double grad_ppo_small = finite_diff_grad_tensor2d(ppo_f_small,
        vector<double>(new_logits_small.data.begin(), new_logits_small.data.end()),
        action_idx_val, 1e-3);
    double grad_troll_small = finite_diff_grad_tensor2d(troll_f_small,
        vector<double>(new_logits_small.data.begin(), new_logits_small.data.end()),
        action_idx_val, 1e-3);

    cout << "  PPO clip objective gradient: " << grad_ppo_small << endl;
    cout << "  TROLL objective gradient:     " << grad_troll_small << endl;
    cout << "  -> Within clip range, both gradients flow (similar behavior)." << endl;
}

// ============================================================================
// Demo 3: Core projection validation (matches troll_numpy_core.py __main__)
// ============================================================================
void demo_core_validation() {
    cout << endl << "============================================================" << endl;
    cout << "DEMO 3: Core Projection Validation (matches troll_numpy_core.py)" << endl;
    cout << "============================================================" << endl;

    std::mt19937_64 rng(0);
    std::normal_distribution<double> dist(0.0, 2.0);

    size_t B = 8;
    size_t V = 32000;
    Tensor2D old_logits(B, V);
    for (size_t i = 0; i < B*V; ++i) old_logits.data[i] = dist(rng);

    std::normal_distribution<double> dist2(0.0, 3.0);
    Tensor2D new_logits(B, V);
    for (size_t i = 0; i < B*V; ++i) new_logits.data[i] = old_logits.data[i] + dist2(rng);

    auto sp = sparsify(old_logits, new_logits, 64, 1e-5);
    cout << "Sparse dimension (including rest): " << sp.old_lp_sparse.V
         << " / original vocab: " << V << endl;

    auto proj = project(sp.old_lp_sparse, sp.new_lp_sparse, 0.05);

    cout << "\n=== Projection Results ===" << endl;
    bool all_ok = true;
    for (size_t b = 0; b < B; ++b) {
        cout << "row " << b << ": eta*=" << std::fixed << std::setprecision(4) << proj.eta_star(b)
             << ", KL(pi||old)=" << std::setprecision(6) << proj.kl_final(b)
             << " (constraint: <=0.05)" << endl;
        if (proj.kl_final(b) > 0.05 + 1e-4) all_ok = false;
    }

    if (all_ok) {
        cout << "\nOK: All samples satisfy KL(pi||old) <= epsilon." << endl;
    } else {
        cout << "\nERROR: KL constraint violated!" << endl;
    }
}

// ============================================================================
// Main
// ============================================================================
int main() {
    cout << std::setprecision(6);
    demo_gradient_sweep();
    demo_loss_compare();
    demo_core_validation();
    return 0;
}
