// Piecewise cubics through given points (decision 0025).
//
// Spline: the cubic spline s with s(x_i) = y_i and s, s', s'' continuous, held by its second derivatives M_i at the
// nodes. On [x_i, x_{i+1}] of length h, with b = (x − x_i)/h and a = 1 − b,
//
//   s(x) = a y_i + b y_{i+1} + ((a³ − a) M_i + (b³ − b) M_{i+1}) h²/6,
//
// and continuity of s' gives the tridiagonal equations h_{i−1} M_{i−1} + 2(h_{i−1} + h_i) M_i + h_i M_{i+1} =
// 6 ((y_{i+1} − y_i)/h_i − (y_i − y_{i−1})/h_{i−1}) (de Boor 2001, A Practical Guide to Splines, rev. ed., ch. IV).
// The two conditions that are left over are the ends':
//   not_a_knot  s''' continuous at the second and the last but one node: cubics are reproduced, the error is O(h⁴)
//               up to the ends;
//   natural     M = 0 at the ends: O(h²) near them unless the function's own second derivative vanishes;
//   clamped     s' given at the ends: O(h⁴).
//
// Monotone: the piecewise cubic Hermite interpolant of Steffen (1990, A&A 239, 443), s' continuous and s'' not, which
// is monotone wherever the data are and has its extrema only at nodes: for tables with edges, where a spline
// overshoots.
//
// Both refuse an argument outside their nodes (beyond a relative 1e-10 of the range, which rounding may bring): what
// lies outside is the caller's to model. Finding the interval first tries where equal spacing would put it.
//
// Checks: tests/check_spline.cpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace calx::approximation {

namespace detail {

// The nodes of a piecewise function, increasing strictly, and the interval that holds an argument.
class Nodes {
 public:
  Nodes() = default;
  explicit Nodes(std::vector<double> x) : x_(std::move(x)) {
    if (x_.size() < 2) throw std::invalid_argument("calx::approximation: two nodes or more");
    for (std::size_t i = 0; i < x_.size(); i++)
      if (!std::isfinite(x_[i]) || (i && !(x_[i] > x_[i - 1]))) throw std::invalid_argument("calx::approximation: nodes finite and increasing");
    per_unit_ = static_cast<double>(x_.size() - 1) / (x_.back() - x_.front());
    slack_ = 1e-10 * (x_.back() - x_.front());
  }
  std::size_t size() const { return x_.size(); }
  double operator[](std::size_t i) const { return x_[i]; }
  double front() const { return x_.front(); }
  double back() const { return x_.back(); }
  const std::vector<double>& all() const { return x_; }
  // i with x_i <= x < x_{i+1}; the last interval holds the last node.
  std::size_t interval(double x) const {
    const std::size_t last = x_.size() - 2;
    if (!(x >= x_.front())) {
      if (x >= x_.front() - slack_) return 0;
      throw std::out_of_range("calx::approximation: an argument below the first node");
    }
    if (x >= x_.back()) {
      if (x <= x_.back() + slack_) return last;
      throw std::out_of_range("calx::approximation: an argument above the last node");
    }
    const std::size_t g = std::min(last, static_cast<std::size_t>((x - x_.front()) * per_unit_));
    if (x_[g] <= x && x < x_[g + 1]) return g;
    if (g > 0 && x_[g - 1] <= x && x < x_[g]) return g - 1;
    if (g < last && x_[g + 1] <= x && x < x_[g + 2]) return g + 1;
    return static_cast<std::size_t>(std::upper_bound(x_.begin(), x_.end(), x) - x_.begin()) - 1;
  }

 private:
  std::vector<double> x_;
  double per_unit_ = 0, slack_ = 0;
};

}  // namespace detail

enum class Ends { not_a_knot, natural, clamped };

class Spline {
 public:
  Spline() = default;
  // d0 and d1 are the slopes at the two ends, read only when they are clamped.
  Spline(std::vector<double> x, std::vector<double> y, Ends ends = Ends::not_a_knot, double d0 = 0, double d1 = 0) : x_(std::move(x)), y_(std::move(y)) {
    const std::size_t n = x_.size();
    if (y_.size() != n) throw std::invalid_argument("calx::approximation::Spline: as many values as nodes");
    m_.assign(n, 0.0);
    auto slope = [&](std::size_t i) { return (y_[i + 1] - y_[i]) / (x_[i + 1] - x_[i]); };
    if (n == 2) {
      if (ends == Ends::clamped) {  // the cubic with the two slopes
        const double h = x_[1] - x_[0], s = slope(0);
        m_[0] = (6 * s - 4 * d0 - 2 * d1) / h;
        m_[1] = (-6 * s + 2 * d0 + 4 * d1) / h;
      }
      finish();
      return;
    }
    std::vector<double> lower(n, 0.0), diagonal(n, 1.0), upper(n, 0.0), right(n, 0.0);
    for (std::size_t i = 1; i + 1 < n; i++) {
      const double a = x_[i] - x_[i - 1], b = x_[i + 1] - x_[i];
      lower[i] = a;
      diagonal[i] = 2 * (a + b);
      upper[i] = b;
      right[i] = 6 * (slope(i) - slope(i - 1));
    }
    const double h0 = x_[1] - x_[0], h1 = x_[2] - x_[1], k0 = x_[n - 1] - x_[n - 2], k1 = x_[n - 2] - x_[n - 3];
    if (ends == Ends::clamped) {
      diagonal[0] = 2 * h0;
      upper[0] = h0;
      right[0] = 6 * (slope(0) - d0);
      diagonal[n - 1] = 2 * k0;
      lower[n - 1] = k0;
      right[n - 1] = 6 * (d1 - slope(n - 2));
    } else if (ends == Ends::not_a_knot) {
      if (n == 3) {  // one parabola
        const double m = 2 * (slope(1) - slope(0)) / (h0 + h1);
        m_ = {m, m, m};
        finish();
        return;
      }
      // M_0 = M_1 (1 + h₀/h₁) − M_2 h₀/h₁ put into the second equation, and the same at the other end.
      diagonal[1] += h0 * (1 + h0 / h1);
      upper[1] -= h0 * h0 / h1;
      diagonal[n - 2] += k0 * (1 + k0 / k1);
      lower[n - 2] -= k0 * k0 / k1;
      lower[1] = upper[n - 2] = 0;
    }
    const std::size_t first = ends == Ends::clamped ? 0 : 1, end = ends == Ends::clamped ? n : n - 1;
    for (std::size_t i = first + 1; i < end; i++) {
      const double w = lower[i] / diagonal[i - 1];
      diagonal[i] -= w * upper[i - 1];
      right[i] -= w * right[i - 1];
    }
    m_[end - 1] = right[end - 1] / diagonal[end - 1];
    for (std::size_t i = end - 1; i-- > first;) m_[i] = (right[i] - upper[i] * m_[i + 1]) / diagonal[i];
    if (ends == Ends::not_a_knot) {
      m_[0] = m_[1] * (1 + h0 / h1) - m_[2] * h0 / h1;
      m_[n - 1] = m_[n - 2] * (1 + k0 / k1) - m_[n - 3] * k0 / k1;
    }
    finish();
  }

  double operator()(double x) const {
    const std::size_t i = x_.interval(x);
    const double h = x_[i + 1] - x_[i], b = (x - x_[i]) / h, a = 1 - b;
    return a * y_[i] + b * y_[i + 1] - a * b * ((1 + a) * m_[i] + (1 + b) * m_[i + 1]) * h * h / 6;
  }
  double derivative(double x) const {
    const std::size_t i = x_.interval(x);
    const double h = x_[i + 1] - x_[i], b = (x - x_[i]) / h, a = 1 - b;
    return (y_[i + 1] - y_[i]) / h + ((1 - 3 * a * a) * m_[i] + (3 * b * b - 1) * m_[i + 1]) * h / 6;
  }
  double second_derivative(double x) const {
    const std::size_t i = x_.interval(x);
    const double b = (x - x_[i]) / (x_[i + 1] - x_[i]);
    return (1 - b) * m_[i] + b * m_[i + 1];
  }
  // ∫ s from the first node to x, and between two arguments.
  double primitive(double x) const {
    const std::size_t i = x_.interval(x);
    const double h = x_[i + 1] - x_[i], b = (x - x_[i]) / h, a = 1 - b;
    const double c = 1 - a * a, d = b * b;  // ∫ a = h c/2; ∫ (a³ − a) = −h c²/4; ∫ (b³ − b) = h d (d − 2)/4
    return cumulative_[i] + h * (0.5 * (c * y_[i] + d * y_[i + 1]) + h * h / 24 * (-c * c * m_[i] + d * (d - 2) * m_[i + 1]));
  }
  double integral(double a, double b) const { return primitive(b) - primitive(a); }

  double front() const { return x_.front(); }
  double back() const { return x_.back(); }
  const std::vector<double>& nodes() const { return x_.all(); }
  const std::vector<double>& values() const { return y_; }

 private:
  detail::Nodes x_;
  std::vector<double> y_, m_, cumulative_;
  void finish() {
    cumulative_.assign(x_.size(), 0.0);
    for (std::size_t i = 0; i + 1 < x_.size(); i++) {
      const double h = x_[i + 1] - x_[i];
      cumulative_[i + 1] = cumulative_[i] + h * (0.5 * (y_[i] + y_[i + 1]) - h * h / 24 * (m_[i] + m_[i + 1]));
    }
  }
};

// Steffen's slopes: at an inner node the slope of the parabola through three nodes, limited so that the cubic stays
// between its two values, and 0 where the data turn; at an end the one-sided parabola's, limited the same way.
inline std::vector<double> monotone_slopes(const std::vector<double>& x, const std::vector<double>& y) {
  const std::size_t n = x.size();
  if (n < 2 || y.size() != n) throw std::invalid_argument("calx::approximation::monotone_slopes: two nodes or more, as many values");
  std::vector<double> d(n);
  auto h = [&](std::size_t i) { return x[i + 1] - x[i]; };
  auto s = [&](std::size_t i) { return (y[i + 1] - y[i]) / h(i); };
  if (n == 2) { d[0] = d[1] = s(0); return d; }
  for (std::size_t i = 1; i + 1 < n; i++) {
    const double a = s(i - 1), b = s(i), p = (a * h(i) + b * h(i - 1)) / (h(i - 1) + h(i));
    d[i] = a * b <= 0 ? 0 : std::copysign(std::min(2 * std::min(std::fabs(a), std::fabs(b)), std::fabs(p)), a);
  }
  auto end = [](double s0, double s1, double h0, double h1) {
    const double p = s0 * (1 + h0 / (h0 + h1)) - s1 * h0 / (h0 + h1);
    if (p * s0 <= 0) return 0.0;
    return std::fabs(p) > 2 * std::fabs(s0) ? 2 * s0 : p;
  };
  d[0] = end(s(0), s(1), h(0), h(1));
  d[n - 1] = end(s(n - 2), s(n - 3), h(n - 2), h(n - 3));
  return d;
}

class Monotone {
 public:
  Monotone() = default;
  Monotone(std::vector<double> x, std::vector<double> y) : x_(std::move(x)), y_(std::move(y)) {
    if (y_.size() != x_.size()) throw std::invalid_argument("calx::approximation::Monotone: as many values as nodes");
    d_ = monotone_slopes(x_.all(), y_);
  }
  double operator()(double x) const {
    const std::size_t i = x_.interval(x);
    const double h = x_[i + 1] - x_[i], b = (x - x_[i]) / h, a = 1 - b;
    return a * a * (1 + 2 * b) * y_[i] + b * b * (1 + 2 * a) * y_[i + 1] + h * a * b * (a * d_[i] - b * d_[i + 1]);
  }
  double derivative(double x) const {
    const std::size_t i = x_.interval(x);
    const double h = x_[i + 1] - x_[i], b = (x - x_[i]) / h, a = 1 - b;
    return 6 * a * b * (y_[i + 1] - y_[i]) / h + a * (a - 2 * b) * d_[i] + b * (b - 2 * a) * d_[i + 1];
  }
  double front() const { return x_.front(); }
  double back() const { return x_.back(); }
  const std::vector<double>& nodes() const { return x_.all(); }
  const std::vector<double>& values() const { return y_; }

 private:
  detail::Nodes x_;
  std::vector<double> y_, d_;
};

}  // namespace calx::approximation
