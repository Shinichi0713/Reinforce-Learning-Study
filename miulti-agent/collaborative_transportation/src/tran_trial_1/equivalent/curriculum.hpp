#pragma once
#include <string>
#include <deque>
#include <vector>
#include <numeric>

namespace cm {

class StageCurriculum {
public:
    static constexpr const char* STAGES[] = {"A", "B", "C"};

    StageCurriculum(int window = 50, double up = 0.8, double down = 0.3,
                    double diff_step = 0.1, const std::string& start_stage = "A")
        : window_(window), up_(up), down_(down), diff_step_(diff_step) {
        idx_ = stage_to_idx(start_stage);
        difficulty_ = 0.0;
    }

    std::string stage() const { return STAGES[idx_]; }

    struct Options {
        std::string stage;
        double difficulty;
    };

    Options options() const {
        return {STAGES[idx_], difficulty_};
    }

    std::string level() const {
        return std::string(STAGES[idx_]) + "_" + std::to_string(difficulty_);
    }

    struct StateDict {
        int idx;
        double difficulty;
        std::vector<double> hist;
    };

    StateDict state_dict() const {
        return {idx_, difficulty_, std::vector<double>(hist_.begin(), hist_.end())};
    }

    void load_state_dict(const StateDict& d) {
        idx_ = d.idx;
        difficulty_ = d.difficulty;
        hist_.assign(d.hist.begin(), d.hist.end());
    }

    Options update(bool success) {
        hist_.push_back(success ? 1.0 : 0.0);
        if ((int)hist_.size() == window_) {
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
            } else {
                hist_.clear();
            }
        }
        return options();
    }

private:
    int stage_to_idx(const std::string& s) const {
        if (s == "A") return 0;
        if (s == "B") return 1;
        return 2;
    }

    int window_;
    double up_, down_, diff_step_;
    int idx_ = 0;
    double difficulty_ = 0.0;
    std::deque<double> hist_;
};

} // namespace cm
