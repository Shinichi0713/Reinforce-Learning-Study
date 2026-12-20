#pragma once
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
#include <numeric>
#include <cstddef>

namespace cm {

struct Vec2 {
    double x = 0.0, y = 0.0;
    Vec2() = default;
    Vec2(double x_, double y_) : x(x_), y(y_) {}
    Vec2 operator+(const Vec2& o) const { return Vec2(x + o.x, y + o.y); }
    Vec2 operator-(const Vec2& o) const { return Vec2(x - o.x, y - o.y); }
    Vec2 operator*(double s) const { return Vec2(x * s, y * s); }
    Vec2 operator/(double s) const { return Vec2(x / s, y / s); }
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(const Vec2& o) { x -= o.x; y -= o.y; return *this; }
    Vec2& operator*=(double s) { x *= s; y *= s; return *this; }
    Vec2& operator/=(double s) { x /= s; y /= s; return *this; }
};

inline Vec2 operator*(double s, const Vec2& v) { return v * s; }
inline double dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline double norm(const Vec2& v) { return std::sqrt(dot(v, v)); }
inline double norm2(const Vec2& v) { return dot(v, v); }
inline Vec2 normalize(const Vec2& v) {
    double n = norm(v);
    return n > 1e-12 ? v / n : Vec2(0.0, 0.0);
}
inline Vec2 perp(const Vec2& v) { return Vec2(-v.y, v.x); }
inline Vec2 rotate(const Vec2& v, double yaw) {
    double c = std::cos(yaw), s = std::sin(yaw);
    return Vec2(c * v.x - s * v.y, s * v.x + c * v.y);
}

// 軽量 2D 配列
template<typename T>
struct Array2D {
    std::size_t W = 0, H = 0;
    std::vector<T> data;
    Array2D() = default;
    Array2D(std::size_t w, std::size_t h, T init = T{}) : W(w), H(h), data(w * h, init) {}
    void resize(std::size_t w, std::size_t h, T init = T{}) {
        W = w; H = h; data.assign(w * h, init);
    }
    inline T& operator()(std::size_t i, std::size_t j) { return data[i * H + j]; }
    inline const T& operator()(std::size_t i, std::size_t j) const { return data[i * H + j]; }
    inline bool in_bounds(std::size_t i, std::size_t j) const { return i < W && j < H; }
};

using BoolArray2D = Array2D<bool>;
using IntArray2D = Array2D<int>;
using DoubleArray2D = Array2D<double>;

// 軽量な 1D/2D float 配列（観測用）
struct FloatArray {
    std::vector<float> data;
    std::size_t rows = 0, cols = 0;
    FloatArray() = default;
    FloatArray(std::size_t r, std::size_t c, float v = 0.0f) : data(r * c, v), rows(r), cols(c) {}
    inline float& operator()(std::size_t i, std::size_t j) { return data[i * cols + j]; }
    inline const float& operator()(std::size_t i, std::size_t j) const { return data[i * cols + j]; }
};

inline double clip(double x, double lo, double hi) {
    return std::max(lo, std::min(hi, x));
}

inline double mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

} // namespace cm
