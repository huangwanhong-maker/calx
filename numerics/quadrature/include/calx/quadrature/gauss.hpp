// Gauss's rules of any order, and double-exponential quadrature for ends where an integrand is singular (decision 0025).
//
// gauss_legendre(n): nodes and weights on [−1, 1], exact for polynomials of degree 2n − 1; Newton's method on P_n from
// Tricomi's first guesses, P_n and P_n′ by their recurrences (Press et al. 2007, Numerical Recipes, 3rd ed., §4.6).
// gauss_laguerre(n, α): for ∫₀^∞ x^α e^{−x} f(x) dx, the eigenvalues and first components of the Jacobi matrix with
// diagonal 2k + 1 + α and off-diagonal √(k(k + α)) (Golub and Welsch 1969, Math. Comp. 23, 221). gauss_hermite(n): for
// ∫ e^{−x²} f(x) dx, the same with diagonal 0 and off-diagonal √(k/2).
//
// tanh_sinh(f, a, b): ∫_a^b f by x = (a + b)/2 + (b − a)/2 tanh(π/2 sinh t), which turns any integrable singularity at an
// end into a doubly exponential decay, so that the trapezoidal rule in t converges exponentially (Takahasi and Mori 1974).
// f is called as f(x, d), d the distance of x from the nearer end, which does not lose digits there as b − x would.
// half_line(f, a): ∫_a^∞ f by x = a + exp(π/2 sinh t), for algebraic decay or singularity at a; `exponential` for an
// integrand that itself falls as e^{−x}, by x = a + exp(t − e^{−t}). Both halve the step until two levels agree.
//
// Checks: tests/check_gauss.cpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include <calx/linalg/eigen.hpp>
#include <calx/quadrature/gauss_kronrod.hpp>

namespace calx::quadrature {

struct Rule {
  std::vector<double> x, w;  // nodes, increasing, and weights
  template <class F>
  double operator()(F&& f) const {
    double s = 0;
    for (std::size_t i = 0; i < x.size(); i++) s += w[i] * f(x[i]);
    return s;
  }
  // The rule for [−1, 1] carried to [a, b].
  template <class F>
  double on(double a, double b, F&& f) const {
    const double c = 0.5 * (a + b), h = 0.5 * (b - a);
    double s = 0;
    for (std::size_t i = 0; i < x.size(); i++) s += w[i] * f(c + h * x[i]);
    return s * h;
  }
};

inline Rule gauss_legendre(std::size_t n) {
  if (n == 0) throw std::invalid_argument("calx::quadrature::gauss_legendre: one node or more");
  Rule r{std::vector<double>(n), std::vector<double>(n)};
  const double N = static_cast<double>(n);
  for (std::size_t i = 0; i < (n + 1) / 2; i++) {
    double z = std::cos(std::numbers::pi * (static_cast<double>(i) + 0.75) / (N + 0.5)) * (1 - (1 - 1 / N) / (8 * N * N)), p = 0, d = 1;
    if (2 * i + 1 == n) z = 0;
    for (int it = 0; it < 20; it++) {
      double a = 1, b = 0;
      for (std::size_t k = 0; k < n; k++) {
        const double c = b, K = static_cast<double>(k);
        b = a;
        a = ((2 * K + 1) * z * b - K * c) / (K + 1);
      }
      p = a;
      d = N * (z * a - b) / (z * z - 1);
      const double step = p / d;
      z -= step;
      if (std::fabs(step) < 1e-16) break;
    }
    r.x[i] = -z;
    r.x[n - 1 - i] = z;
    r.w[i] = r.w[n - 1 - i] = 2 / ((1 - z * z) * d * d);
  }
  return r;
}

namespace detail {
inline Rule golub_welsch(const std::vector<double>& diagonal, const std::vector<double>& off, double total) {
  const std::size_t n = diagonal.size();
  calx::linalg::Matrix J(n);
  for (std::size_t i = 0; i < n; i++) {
    J(i, i) = diagonal[i];
    if (i + 1 < n) J(i, i + 1) = J(i + 1, i) = off[i];
  }
  const calx::linalg::SymmetricEigen e = calx::linalg::symmetric_eigen(J);
  std::vector<std::pair<double, double>> v(n);
  for (std::size_t k = 0; k < n; k++) v[k] = {e.values[k], total * e.vectors(0, k) * e.vectors(0, k)};
  std::sort(v.begin(), v.end());
  Rule r;
  for (const auto& [x, w] : v) { r.x.push_back(x); r.w.push_back(w); }
  return r;
}
}  // namespace detail

inline Rule gauss_laguerre(std::size_t n, double alpha = 0) {
  if (n == 0 || !(alpha > -1)) throw std::invalid_argument("calx::quadrature::gauss_laguerre: one node or more, α > −1");
  std::vector<double> d(n), o(n);
  for (std::size_t k = 0; k < n; k++) {
    const double K = static_cast<double>(k);
    d[k] = 2 * K + 1 + alpha;
    o[k] = std::sqrt((K + 1) * (K + 1 + alpha));
  }
  return detail::golub_welsch(d, o, std::tgamma(alpha + 1));
}
inline Rule gauss_hermite(std::size_t n) {
  if (n == 0) throw std::invalid_argument("calx::quadrature::gauss_hermite: one node or more");
  std::vector<double> d(n, 0.0), o(n);
  for (std::size_t k = 0; k < n; k++) o[k] = std::sqrt(0.5 * static_cast<double>(k + 1));
  return detail::golub_welsch(d, o, std::sqrt(std::numbers::pi));
}

namespace detail {
// Σ_k h g(kh) over |kh| ≤ 6.6, where exp(π/2 sinh t) spans the double precision numbers, h halved until two levels agree.
// The error falls as the square of itself at each level, so the value at hand is far better than `error`, the last change.
template <class G>
Estimate double_exponential(G&& g, double absolute, double relative) {
  Estimate out;
  auto sweep = [&](double h, int first, int stride) {
    double s = 0;
    for (int k = first; k * h <= 6.6; k += stride)
      for (int side = k == 0 ? 1 : -1; side <= 1; side += 2) {
        const double v = g(side * k * h);
        out.evaluations++;
        if (std::isfinite(v)) s += v;  // 0 · ∞ beyond the range of the numbers
      }
    return s;
  };
  double h = 0.5, sum = sweep(h, 0, 1);
  out.value = h * sum;
  for (int level = 1; level <= 9 && !out.converged; level++) {
    h *= 0.5;
    sum += sweep(h, 1, 2);
    out.error = std::fabs(h * sum - out.value);
    out.value = h * sum;
    out.intervals = level;
    out.converged = level >= 2 && out.error <= std::max(absolute, relative * std::fabs(out.value));
  }
  return out;
}
}  // namespace detail

template <class F>
inline Estimate tanh_sinh(F&& f, double a, double b, double absolute = 0, double relative = 1e-13) {
  const double h = 0.5 * (b - a);
  return detail::double_exponential(
      [&](double t) {
        const double u = 0.5 * std::numbers::pi * std::sinh(t), e = std::exp(-std::fabs(u)), q = 2 * e * e / (1 + e * e);  // q = 1 − tanh|u|
        const double d = h * q, x = u < 0 ? a + d : b - d;
        if (!(d > 0)) return 0.0;
        return f(x, d) * h * 0.5 * std::numbers::pi * std::cosh(t) * 4 * e * e / ((1 + e * e) * (1 + e * e));
      },
      absolute, relative);
}

enum class Tail { algebraic, exponential };
template <class F>
inline Estimate half_line(F&& f, double a, Tail tail = Tail::algebraic, double absolute = 0, double relative = 1e-13) {
  if (tail == Tail::algebraic)
    return detail::double_exponential(
        [&](double t) {
          const double q = std::exp(0.5 * std::numbers::pi * std::sinh(t));
          return f(a + q, q) * q * 0.5 * std::numbers::pi * std::cosh(t);
        },
        absolute, relative);
  return detail::double_exponential(
      [&](double t) {
        const double e = std::exp(-t), q = std::exp(t - e);
        return f(a + q, q) * q * (1 + e);
      },
      absolute, relative);
}

}  // namespace calx::quadrature
