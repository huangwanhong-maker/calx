// Bessel functions of the first kind at integer orders, modified and spherical ones (decision 0025).
//
// bessel_j(n, x), bessel_i(n, x), bessel_k(ν, x): each from an integral that the trapezoidal rule takes to rounding.
//   J_n(x) = (1/π) ∫₀^π cos(nθ − x sin θ) dθ            (DLMF 10.9.2)
//   I_n(x) = (1/π) ∫₀^π e^{x cos θ} cos nθ dθ           (DLMF 10.32.3)
//   K_ν(x) = ∫₀^∞ e^{−x cosh t} cosh νt dt,  x > 0      (DLMF 10.32.9)
// The first two integrands are periodic and entire, so N equal steps of the circle leave only the aliases J_{n±N}(x),
// I_{n±N}(x) …, below rounding once N exceeds |n| + |x| by a few times |x|^{1/3}; the third falls doubly exponentially and is
// analytic in |Im t| < π/2, so a step of h leaves e^{−π²/h} for moderate x, and for large x, where it is nearly e^{−xt²/2},
// e^{−2π²/(xh²)}: h = min(1/8, 0.6/√x) keeps both below rounding. `scaled` gives e^{−|x|} I_n and e^{x} K_ν, which neither
// overflow nor underflow. Cost O(|x| + n) for J, O(√|x| + n) for I and K. Accuracy about 1e-15 for J, absolute, 1e-14
// for I_n against I_0 (relative accuracy is lost where a function is small beside that), 1e-14 for K, relative.
//
// spherical_bessel(L, x): j_0(x) … j_L(x) together. Upward recurrence j_{ℓ+1} = (2ℓ + 1)/x j_ℓ − j_{ℓ−1} (DLMF 10.51.1) is
// stable while ℓ < x; above x it is run downward from where j is negligible (Miller's method), both from zero and
// scaled to j_0 or j_1, whichever is larger. Relative accuracy about 1e-13 except next to zeros; a value under 1e-280 is
// returned as 0.
//
// Checks: tests/check_bessel.cpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace calx::special_functions {

inline double bessel_j(int n, double x) {
  const double a = std::fabs(x);
  const int m = std::abs(n);
  const int N = static_cast<int>(m + a + 8 * std::cbrt(a)) + 24;  // half of the circle's steps
  double s = 0.5 * (1 + (m % 2 ? -1.0 : 1.0));                     // θ = 0 and π: cos(nπ)
  for (int k = 1; k < N; k++) {
    const double t = std::numbers::pi * k / N;
    s += std::cos(m * t - x * std::sin(t));
  }
  const double v = s / N;
  return n < 0 && m % 2 ? -v : v;
}

// I_n(x); scaled: e^{−|x|} I_n(x).
inline double bessel_i(int n, double x, bool scaled = false) {
  const double a = std::fabs(x);
  const int m = std::abs(n);
  const int N = static_cast<int>(m + 8 * std::sqrt(a)) + 32;
  double s = 0.5 * (1 + (m % 2 ? -1.0 : 1.0) * std::exp(-2 * a));
  for (int k = 1; k < N; k++) {
    const double t = std::numbers::pi * k / N;
    s += std::exp(a * (std::cos(t) - 1)) * std::cos(m * t);
  }
  const double v = s / N * (x < 0 && m % 2 ? -1 : 1);
  return scaled ? v : v * std::exp(a);
}

// K_ν(x) for any real order and x > 0; scaled: e^{x} K_ν(x).
inline double bessel_k(double nu, double x, bool scaled = false) {
  if (!(x > 0)) throw std::domain_error("calx::special_functions::bessel_k: an argument > 0");
  const double h = std::min(0.125, 0.6 / std::sqrt(x));
  const double v = std::fabs(nu);
  double s = 0.5;
  for (int k = 1; k < 100000; k++) {
    const double t = k * h, sh = std::sinh(0.5 * t);
    const double e = -2 * x * sh * sh + v * t;  // e^{−x(cosh t − 1)} cosh νt = e^{e} (1 + e^{−2νt})/2
    const double term = 0.5 * std::exp(e) * (1 + std::exp(-2 * v * t));
    s += term;
    if (term < 1e-18 * s && x * std::sinh(t) > v) break;
  }
  const double out = h * s;
  return scaled ? out : out * std::exp(-x);
}

// j_0(x) … j_L(x), x ≥ 0, written to j[0 … L].
inline void spherical_bessel(std::size_t L, double x, double* j) {
  if (!(x >= 0)) throw std::domain_error("calx::special_functions::spherical_bessel: an argument ≥ 0");
  if (x < 1e-4) {  // j_ℓ = x^ℓ/(2ℓ + 1)!! (1 − x²/(2(2ℓ + 3)) + …)
    double p = 1;
    for (std::size_t l = 0; l <= L; l++) {
      const double d = static_cast<double>(2 * l + 3);
      j[l] = p * (1 - x * x / (2 * d) * (1 - x * x / (4 * (d + 2))));
      p *= x / d;
    }
    return;
  }
  const double s = std::sin(x), c = std::cos(x), inverse = 1 / x;
  const double j0 = s * inverse, j1 = x < 0.5 ? x / 3 * (1 - x * x / 10 * (1 - x * x / 28 * (1 - x * x / 54 * (1 - x * x / 88 * (1 - x * x / 130))))) : (j0 - c) * inverse;
  j[0] = j0;
  if (L == 0) return;
  j[1] = j1;
  const std::size_t up = x < 1.5 ? 1 : std::min<std::size_t>(L, static_cast<std::size_t>(x));
  for (std::size_t l = 1; l < up; l++) j[l + 1] = (2 * static_cast<double>(l) + 1) * inverse * j[l] - j[l - 1];
  if (up >= L) return;
  // Downward from M, far enough above max(L, x) that the start is forgotten.
  const double top = std::max(static_cast<double>(L), x);
  const std::size_t M = static_cast<std::size_t>(top + 12 * std::cbrt(top)) + 30;
  double a = 0, b = 1e-280;  // at ℓ + 1 and ℓ
  for (std::size_t l = M; l > up; l--) {
    if (l <= L) j[l] = b;
    const double lower = (2 * static_cast<double>(l) + 1) * inverse * b - a;
    a = b;
    b = lower;
    if (std::fabs(b) > 1e250) {
      a *= 1e-250;
      b *= 1e-250;
      for (std::size_t k = l; k <= L; k++) j[k] *= 1e-250;
    }
  }
  // Now b stands for j_up and a for j_{up+1}: scaled on the larger of j_up and j_{up−1}.
  double scale;
  const double below = (2 * static_cast<double>(up) + 1) * inverse * b - a;
  if (std::fabs(b) * 1.0 >= std::fabs(below)) scale = j[up] / b; else scale = j[up - 1] / below;
  for (std::size_t l = up + 1; l <= L; l++) j[l] *= scale;
}
inline std::vector<double> spherical_bessel(std::size_t L, double x) {
  std::vector<double> j(L + 1);
  spherical_bessel(L, x, j.data());
  return j;
}

}  // namespace calx::special_functions
