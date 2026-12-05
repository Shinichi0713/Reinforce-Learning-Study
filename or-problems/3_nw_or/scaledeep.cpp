// scaledeep.cpp
// Abilene(12 nodes, 15 links) を用いた ScaleDeep 概念検証の C++17 実装
// 依存: 標準ライブラリのみ
// ビルド: g++ -std=c++17 -O2 -o scaledeep scaledeep.cpp
// 実行: ./scaledeep

#include <bits/stdc++.h>
using namespace std;

// ------------------------------------------------------------
// 1. トポロジ定義
// ------------------------------------------------------------
struct Link {
    int u, v;
    double capacity;
};

struct Topology {
    int n_nodes;
    vector<string> node_names;
    vector<Link> links; // 無向リンク (15本)
    vector<vector<pair<int,int>>> adj; // (隣接ノード, link_index)
};

Topology build_abilene() {
    Topology topo;
    topo.n_nodes = 12;
    topo.node_names = {
        "ATLAM5","ATLAng","CHINng","DNVRng","HSTNng","IPLSng",
        "KSCYng","LOSAng","NYCMng","SNVAng","STTLng","WASHng"
    };
    // Abilene 無向15リンク
    vector<pair<int,int>> edges = {
        {0,1},   // ATLAM5 - ATLAng
        {1,11},  // ATLAng - WASHng
        {0,4},   // ATLAM5 - HSTNng
        {0,7},   // ATLAM5 - LOSAng
        {2,5},   // CHINng - IPLSng
        {2,8},   // CHINng - NYCMng
        {3,6},   // DNVRng - KSCYng
        {3,9},   // DNVRng - SNVAng
        {3,10},  // DNVRng - STTLng
        {4,6},   // HSTNng - KSCYng
        {4,7},   // HSTNng - LOSAng
        {5,1},   // IPLSng - ATLAng
        {8,11},  // NYCMng - WASHng
        {9,10},  // SNVAng - STTLng
        {9,7},   // SNVAng - LOSAng
    };
    for (auto [u,v] : edges) {
        topo.links.push_back({u, v, 1.0});
    }
    topo.adj.assign(topo.n_nodes, {});
    for (int i = 0; i < (int)topo.links.size(); ++i) {
        int u = topo.links[i].u;
        int v = topo.links[i].v;
        topo.adj[u].push_back({v, i});
        topo.adj[v].push_back({u, i});
    }
    return topo;
}

// ------------------------------------------------------------
// 2. 地理距離 (Haversine)
// ------------------------------------------------------------
struct Geo {
    double lat, lon;
};

double haversine(double lat1, double lon1, double lat2, double lon2) {
    const double R = 6371.0;
    double dlat = (lat2 - lat1) * M_PI / 180.0;
    double dlon = (lon2 - lon1) * M_PI / 180.0;
    double a = sin(dlat/2)*sin(dlat/2)
             + cos(lat1*M_PI/180.0)*cos(lat2*M_PI/180.0)*sin(dlon/2)*sin(dlon/2);
    return R * 2.0 * atan2(sqrt(a), sqrt(1.0-a));
}

vector<vector<double>> build_distance_matrix(const Topology& topo) {
    vector<Geo> geo = {
        {33.76, -84.42},   // ATLAM5
        {33.76, -84.42},   // ATLAng
        {41.88, -87.63},   // CHINng
        {39.74, -104.99},  // DNVRng
        {29.76, -95.37},   // HSTNng
        {39.77, -86.16},   // IPLSng
        {39.10, -94.58},   // KSCYng
        {34.05, -118.24},  // LOSAng
        {40.71, -74.01},   // NYCMng
        {37.37, -122.03},  // SNVAng
        {47.61, -122.33},  // STTLng
        {38.91, -77.04},   // WASHng
    };
    int n = topo.n_nodes;
    vector<vector<double>> dist(n, vector<double>(n, 1e9));
    for (int i = 0; i < n; ++i) dist[i][i] = 0;
    for (auto &lk : topo.links) {
        double d = haversine(geo[lk.u].lat, geo[lk.u].lon,
                             geo[lk.v].lat, geo[lk.v].lon);
        dist[lk.u][lk.v] = d;
        dist[lk.v][lk.u] = d;
    }
    for (int k = 0; k < n; ++k)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j]);
    return dist;
}

// ------------------------------------------------------------
// 3. トラフィック生成 (重力モデル + ホットスポット)
// ------------------------------------------------------------
vector<vector<double>> generate_traffic_matrix(
    int n, double scale, const vector<vector<double>>& dist, mt19937& rng) {

    lognormal_distribution<double> lognorm(0.0, 0.8);
    uniform_int_distribution<int> node_dist(0, n-1);

    vector<double> out_vol(n), in_vol(n);
    for (int i = 0; i < n; ++i) {
        out_vol[i] = lognorm(rng);
        in_vol[i]  = lognorm(rng);
    }

    vector<vector<double>> tm(n, vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            double d = max(dist[i][j], 1.0);
            tm[i][j] = scale * out_vol[i] * in_vol[j] / (d * d);
        }
    }

    for (int h = 0; h < 3; ++h) {
        int s = node_dist(rng);
        int d = node_dist(rng);
        if (s == d) continue;
        tm[s][d] += scale * lognorm(rng) * 3.0;
    }
    return tm;
}

// ------------------------------------------------------------
// 4. ダイクストラ + ECMP 負荷計算 (Brandes 方式)
// ------------------------------------------------------------
void ecmp_load(const Topology& topo,
               const vector<double>& link_weight,
               const vector<vector<double>>& traffic,
               vector<double>& link_load) {
    int n = topo.n_nodes;
    int m = topo.links.size();
    link_load.assign(m, 0.0);
    const double INF = 1e100;

    for (int s = 0; s < n; ++s) {
        vector<double> dist(n, INF);
        vector<vector<int>> pred(n);
        using P = pair<double,int>;
        priority_queue<P, vector<P>, greater<P>> pq;
        dist[s] = 0;
        pq.push({0.0, s});

        while (!pq.empty()) {
            auto [d,u] = pq.top(); pq.pop();
            if (d > dist[u] + 1e-12) continue;
            for (auto [v, lid] : topo.adj[u]) {
                double w = link_weight[lid];
                double nd = d + w;
                if (nd < dist[v] - 1e-12) {
                    dist[v] = nd;
                    pred[v].clear();
                    pred[v].push_back(u);
                    pq.push({nd, v});
                } else if (abs(nd - dist[v]) <= 1e-12) {
                    pred[v].push_back(u);
                }
            }
        }

        vector<double> sigma(n, 0.0);
        sigma[s] = 1.0;
        vector<int> order(n);
        iota(order.begin(), order.end(), 0);
        sort(order.begin(), order.end(),
             [&](int a, int b){ return dist[a] < dist[b]; });

        for (int v : order) {
            for (int u : pred[v]) {
                sigma[v] += sigma[u];
            }
        }

        vector<double> flow(n, 0.0);
        for (int d = 0; d < n; ++d) {
            if (s == d) continue;
            flow[d] = traffic[s][d];
        }

        for (int i = n-1; i >= 0; --i) {
            int w = order[i];
            if (w == s) continue;
            for (int v : pred[w]) {
                int lid = -1;
                for (auto [to, id] : topo.adj[v]) {
                    if (to == w) { lid = id; break; }
                }
                if (lid == -1) continue;
                double frac = (sigma[v] / sigma[w]) * flow[w];
                link_load[lid] += frac;
                flow[v] += frac;
            }
        }
    }
}

// ------------------------------------------------------------
// 5. MLU 計算
// ------------------------------------------------------------
double compute_mlu(const Topology& topo, const vector<double>& link_load) {
    double mlu = 0.0;
    for (int i = 0; i < (int)topo.links.size(); ++i) {
        double util = link_load[i] / topo.links[i].capacity;
        mlu = max(mlu, util);
    }
    return mlu;
}

// ------------------------------------------------------------
// 6. 各手法の評価
// ------------------------------------------------------------

double evaluate_ecmp(const Topology& topo,
                     const vector<vector<double>>& traffic) {
    vector<double> weights(topo.links.size(), 1.0);
    vector<double> load;
    ecmp_load(topo, weights, traffic, load);
    return compute_mlu(topo, load);
}

double search_node_weights(const Topology& topo,
                           const vector<vector<double>>& traffic,
                           const vector<int>& selected_nodes) {
    vector<double> candidates = {0.5, 1.0, 2.0, 5.0};
    int k = (int)selected_nodes.size();
    double best_mlu = 1e100;
    vector<double> assign(k, 1.0);

    function<void(int)> dfs = [&](int idx) {
        if (idx == k) {
            vector<double> weights(topo.links.size(), 1.0);
            for (int i = 0; i < k; ++i) {
                int u = selected_nodes[i];
                for (auto [v, lid] : topo.adj[u]) {
                    weights[lid] = assign[i];
                }
            }
            vector<double> load;
            ecmp_load(topo, weights, traffic, load);
            double mlu = compute_mlu(topo, load);
            if (mlu < best_mlu) best_mlu = mlu;
            return;
        }
        for (double w : candidates) {
            assign[idx] = w;
            dfs(idx + 1);
        }
    };
    dfs(0);
    return best_mlu;
}

double evaluate_random_k(const Topology& topo,
                         const vector<vector<double>>& traffic,
                         int k, mt19937& rng) {
    vector<int> nodes(topo.n_nodes);
    iota(nodes.begin(), nodes.end(), 0);
    shuffle(nodes.begin(), nodes.end(), rng);
    vector<int> selected(nodes.begin(), nodes.begin() + k);
    return search_node_weights(topo, traffic, selected);
}

double evaluate_top_k(const Topology& topo,
                      const vector<vector<double>>& traffic,
                      int k) {
    vector<double> out_vol(topo.n_nodes, 0.0);
    for (int i = 0; i < topo.n_nodes; ++i)
        for (int j = 0; j < topo.n_nodes; ++j)
            out_vol[i] += traffic[i][j];

    vector<int> order(topo.n_nodes);
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(),
         [&](int a, int b){ return out_vol[a] > out_vol[b]; });
    vector<int> selected(order.begin(), order.begin() + k);
    return search_node_weights(topo, traffic, selected);
}

double evaluate_heuristic_all(const Topology& topo,
                              const vector<vector<double>>& traffic) {
    vector<double> weights(topo.links.size(), 1.0);
    vector<double> candidates = {0.5, 1.0, 2.0, 5.0};
    for (int iter = 0; iter < 3; ++iter) {
        for (int u = 0; u < topo.n_nodes; ++u) {
            double best_mlu = 1e100;
            double best_w = 1.0;
            for (double w : candidates) {
                for (auto [v, lid] : topo.adj[u]) weights[lid] = w;
                vector<double> load;
                ecmp_load(topo, weights, traffic, load);
                double mlu = compute_mlu(topo, load);
                if (mlu < best_mlu) {
                    best_mlu = mlu;
                    best_w = w;
                }
            }
            for (auto [v, lid] : topo.adj[u]) weights[lid] = best_w;
        }
    }
    vector<double> load;
    ecmp_load(topo, weights, traffic, load);
    return compute_mlu(topo, load);
}

// ------------------------------------------------------------
// 7. シミュレーション実行
// ------------------------------------------------------------
struct SimResult {
    double mlu_mean = 0;
    double mlu_p95 = 0;
    double mlu_max = 0;
    int overload_steps = 0;
    double loss_ratio_pct = 0;
};

SimResult simulate(const string& name,
    function<double(const vector<vector<double>>&)> evaluator,
    const vector<vector<vector<double>>>& tms) {

    vector<double> mlus;
    double sum_excess = 0.0;
    int overloads = 0;
    for (const auto& tm : tms) {
        double mlu = evaluator(tm);
        mlus.push_back(mlu);
        if (mlu > 1.0) {
            overloads++;
            sum_excess += (mlu - 1.0);
        }
    }
    sort(mlus.begin(), mlus.end());
    SimResult r;
    r.mlu_mean = accumulate(mlus.begin(), mlus.end(), 0.0) / mlus.size();
    r.mlu_p95 = mlus[(size_t)(mlus.size() * 0.95)];
    r.mlu_max = mlus.back();
    r.overload_steps = overloads;
    r.loss_ratio_pct = 100.0 * sum_excess / mlus.size();
    return r;
}

// ------------------------------------------------------------
// 8. メイン
// ------------------------------------------------------------
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    const int SEED = 0;
    const int NUM_TM = 600;
    const int STEPS = 288;
    const int k = 3;
    // Python版と同じMLU範囲(0.6〜0.7)になるよう調整
    const double TRAFFIC_SCALE = 0.025;

    mt19937 rng(SEED);
    Topology topo = build_abilene();
    auto dist = build_distance_matrix(topo);

    vector<vector<vector<double>>> tms;
    for (int i = 0; i < NUM_TM; ++i) {
        tms.push_back(generate_traffic_matrix(topo.n_nodes, TRAFFIC_SCALE, dist, rng));
    }
    vector<vector<vector<double>>> sim_tms(tms.begin(), tms.begin() + STEPS);

    auto res_ecmp = simulate("ECMP", [&](const auto& tm){
        return evaluate_ecmp(topo, tm);
    }, sim_tms);

    auto res_random = simulate("Random-k", [&](const auto& tm){
        return evaluate_random_k(topo, tm, k, rng);
    }, sim_tms);

    auto res_topk = simulate("Top-k(volume)", [&](const auto& tm){
        return evaluate_top_k(topo, tm, k);
    }, sim_tms);

    auto res_heur = simulate("Heuristic-All", [&](const auto& tm){
        return evaluate_heuristic_all(topo, tm);
    }, sim_tms);

    ofstream csv("scaledeep_summary.csv");
    csv << "method,MLU_mean,MLU_p95,MLU_max,overload_steps,loss_ratio_pct\n";
    auto out = [&](const string& name, const SimResult& r) {
        cout << fixed << setprecision(3);
        cout << name << ": "
             << "MLU_mean=" << r.mlu_mean
             << " MLU_p95=" << r.mlu_p95
             << " MLU_max=" << r.mlu_max
             << " overload=" << r.overload_steps
             << " loss=" << setprecision(2) << r.loss_ratio_pct << "%\n";
        csv << name << ","
            << setprecision(6) << r.mlu_mean << ","
            << r.mlu_p95 << ","
            << r.mlu_max << ","
            << r.overload_steps << ","
            << r.loss_ratio_pct << "\n";
    };

    cout << "=== ScaleDeep C++ PoC シミュレーション結果 ("
         << STEPS << " steps, scale=" << TRAFFIC_SCALE << ") ===\n";
    out("ECMP", res_ecmp);
    out("Random-k", res_random);
    out("Top-k(volume)", res_topk);
    out("Heuristic-All", res_heur);

    cout << "\n※ DRL(PPO) と LP(Optimal) は Python版の機械学習/最適化ライブラリに依存するため、\n"
         << "   本C++コードでは Heuristic-All(全ノード貪欲最適化) を LP近似として実装しています。\n";

    csv.close();
    cout << "\n結果を scaledeep_summary.csv に出力しました。\n";
    return 0;
}
