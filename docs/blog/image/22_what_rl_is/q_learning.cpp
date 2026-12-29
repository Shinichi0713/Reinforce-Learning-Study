#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <iomanip>

// ============================================================
//  Simple Q-Learning in C++
//  Environment: 1D Grid World (size = 8)
//  Agent starts at position 0, goal is at position 7.
//  Actions: 0 = left, 1 = right
// ============================================================

class GridWorld {
public:
    static constexpr int SIZE = 8;
    static constexpr int GOAL = 7;
    static constexpr int START = 0;

    GridWorld() : state_(START) {}

    // Reset environment to start state
    int reset() {
        state_ = START;
        return state_;
    }

    // Execute action, return (next_state, reward, done)
    std::tuple<int, double, bool> step(int action) {
        // action: 0 = left, 1 = right
        if (action == 0 && state_ > 0) {
            state_ -= 1;
        } else if (action == 1 && state_ < SIZE - 1) {
            state_ += 1;
        }

        bool done = (state_ == GOAL);
        double reward = done ? 10.0 : -0.1;  // small penalty per step
        return {state_, reward, done};
    }

private:
    int state_;
};

class QLearningAgent {
public:
    QLearningAgent(int n_states, int n_actions,
                   double alpha = 0.1,    // learning rate
                   double gamma = 0.99,   // discount factor
                   double epsilon = 0.2)  // exploration rate
        : n_states_(n_states),
          n_actions_(n_actions),
          alpha_(alpha),
          gamma_(gamma),
          epsilon_(epsilon),
          gen_(std::random_device{}())
    {
        // Initialize Q-table with zeros
        q_table_.assign(n_states_, std::vector<double>(n_actions_, 0.0));
    }

    // Epsilon-greedy action selection
    int chooseAction(int state) {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        if (dist(gen_) < epsilon_) {
            // Explore: random action
            std::uniform_int_distribution<int> action_dist(0, n_actions_ - 1);
            return action_dist(gen_);
        } else {
            // Exploit: best action from Q-table
            return argmax(q_table_[state]);
        }
    }

    // Q-learning update
    void update(int state, int action, double reward, int next_state, bool done) {
        double best_next_q = done ? 0.0 : *std::max_element(q_table_[next_state].begin(),
                                                            q_table_[next_state].end());
        double td_target = reward + gamma_ * best_next_q;
        double td_error = td_target - q_table_[state][action];
        q_table_[state][action] += alpha_ * td_error;
    }

    void printQTable() const {
        std::cout << "\n=== Q-Table ===" << std::endl;
        std::cout << "State |  Left(Q)   Right(Q)  |  Best Action" << std::endl;
        std::cout << "------------------------------------------------" << std::endl;
        for (int s = 0; s < n_states_; ++s) {
            int best_a = argmax(q_table_[s]);
            std::string action_name = (best_a == 0) ? "LEFT " : "RIGHT";
            std::cout << "  " << std::setw(2) << s << "   |  "
                      << std::fixed << std::setprecision(3)
                      << std::setw(7) << q_table_[s][0] << "   "
                      << std::setw(7) << q_table_[s][1] << "  |  "
                      << action_name << std::endl;
        }
    }

private:
    int n_states_;
    int n_actions_;
    double alpha_;
    double gamma_;
    double epsilon_;
    std::vector<std::vector<double>> q_table_;
    std::mt19937 gen_;

    static int argmax(const std::vector<double>& values) {
        return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
    }
};

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "  Q-Learning Demo in C++ (Grid World)  " << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Environment: 1D grid of size 8" << std::endl;
    std::cout << "Start: 0, Goal: 7" << std::endl;
    std::cout << "Actions: 0=Left, 1=Right" << std::endl;
    std::cout << "----------------------------------------" << std::endl;

    GridWorld env;
    QLearningAgent agent(GridWorld::SIZE, 2);

    const int NUM_EPISODES = 500;
    std::vector<double> episode_rewards;

    for (int episode = 0; episode < NUM_EPISODES; ++episode) {
        int state = env.reset();
        double total_reward = 0.0;
        bool done = false;
        int steps = 0;

        while (!done && steps < 100) {
            int action = agent.chooseAction(state);
            auto [next_state, reward, terminal] = env.step(action);
            agent.update(state, action, reward, next_state, terminal);

            state = next_state;
            total_reward += reward;
            done = terminal;
            ++steps;
        }

        episode_rewards.push_back(total_reward);

        // Print progress every 100 episodes
        if ((episode + 1) % 100 == 0) {
            double avg_reward = 0.0;
            for (double r : episode_rewards) avg_reward += r;
            avg_reward /= episode_rewards.size();
            std::cout << "Episode " << std::setw(4) << (episode + 1)
                      << " | Avg Reward: " << std::fixed << std::setprecision(2) << avg_reward
                      << " | Steps: " << steps << std::endl;
            episode_rewards.clear();
        }
    }

    agent.printQTable();

    // Demonstrate learned policy
    std::cout << "\n=== Demonstration of Learned Policy ===" << std::endl;
    int state = env.reset();
    bool done = false;
    int steps = 0;
    std::cout << "Path: " << state;
    while (!done && steps < 20) {
        // Choose best action (no exploration)
        int best_action = (state < GridWorld::GOAL) ? 1 : 0;
        auto [next_state, reward, terminal] = env.step(best_action);
        std::cout << " -> " << next_state;
        state = next_state;
        done = terminal;
        ++steps;
    }
    std::cout << " (Goal reached!)" << std::endl;

    return 0;
}
