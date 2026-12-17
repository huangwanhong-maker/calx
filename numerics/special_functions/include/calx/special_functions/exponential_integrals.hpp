// The exponential integrals and those of the sine and the cosine:
//
//   E_n(x) = ∫₁^∞ e^{−xt}/tⁿ dt,   Ei(x) = −⨍_{−x}^∞ e^{−t}/t dt,
//   Si(x) = ∫₀^x sin t/t dt,       Ci(x) = γ + ln x + ∫₀^x (cos t − 1)/t dt.
//
// Each by its power series where x is small, and by a continued fraction (E_n; and Si and Ci together from E₁ on the
// imaginary axis, E₁(ix) = −Ci(x) + i(Si(x) − π/2)) or, for Ei, the asymptotic series beyond x = 40 (NIST DLMF 6.6, 6.9,
// 6.12, 8.19). Relative accuracy about 1e−15, absolute for Si and Ci and near the zero of Ei at 0.3725.
//
// Checks: tests/check_exponential_integrals.cpp.

#pragma once

#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace calx::special_functions {

// E_n(x), n ≥ 0, x ≥ 0 (x > 0 for n < 2).
inline double exponential_integral(int n, double x) {
  if (n < 0 || !(x >= 0) || (x == 0 && n < 2)) throw std::domain_error("exponential_integral: n ≥ 0 and x ≥ 0, and x > 0 for n < 2");
  if (n == 0) return std::exp(-x) / x;
  if (x == 0) return 1.0 / (n - 1);
  if (x > 1) {  // Lentz's method on the even part of the fraction
    double b = x + n, c = std::numeric_limits<double>::max(), d = 1 / b, h = d;
    for (int i = 1; i < 500; i++) {
      const double a = -static_cast<double>(i) * (n - 1 + i);
      b += 2;
      d = 1 / (a * d + b);
      c = b + a / c;
      const double step = c * d;
      h *= step;
      if (std::fabs(step - 1) < 2e-16) break;
    }
    return h * std::exp(-x);
  }
  const int m = n - 1;
  double sum = m ? 1.0 / m : -std::log(x) - std::numbers::egamma, term = 1;
  for (int i = 1; i < 200; i++) {
    term *= -x / i;
    double add;
    if (i != m) add = -term / (i - m);
    else {
      double psi = -std::numbers::egamma;
      for (int j = 1; j <= m; j++) psi += 1.0 / j;
      add = term * (-std::log(x) + psi);
    }
    sum += add;
    if (std::fabs(add) < 1e-17 * std::fabs(sum) && i > m) break;
  }
  return sum;
}

// Ei(x), x ≠ 0; for x < 0, −E₁(−x).
inline double exponential_integral_principal(double x) {
  if (x == 0) throw std::domain_error("exponential_integral_principal: x ≠ 0");
  if (x < 0) return -exponential_integral(1, -x);
  if (x > 40) {
    double sum = 1, term = 1;
    for (int i = 1; i < 200; i++) {
      const double next = term * i / x;
      if (next >= term || next < 1e-17) break;
      sum += term = next;
    }
    return sum * std::exp(x) / x;
  }
  double sum = 0, term = 1;
  for (int i = 1; i < 300; i++) {
    term *= x / i;
    sum += term / i;
    if (term / i < 1e-17 * sum) break;
  }
  return std::numbers::egamma + std::log(x) + sum;
}

struct SineCosine {
  double sine = 0, cosine = 0;  // Si, Ci
};
inline SineCosine sine_cosine_integrals(double x) {
  if (!(x >= 0)) throw std::domain_error("sine_cosine_integrals: x ≥ 0");
  if (x == 0) return {0, -std::numeric_limits<double>::infinity()};
  if (x <= 4) {
    double s = 0, c = 0, term = 1;
    for (int i = 1; i < 100; i++) {
      term *= x / i;  // xⁱ/i!
      const double v = term / i * ((i / 2) % 2 ? -1 : 1);
      (i % 2 ? s : c) += v;
      if (std::fabs(v) < 1e-18) break;
    }
    return {s, std::numbers::egamma + std::log(x) + c};
  }
  std::complex<double> b(1, x), c = std::numeric_limits<double>::max(), d = 1.0 / b, h = d;
  for (int i = 1; i < 500; i++) {
    const double a = -static_cast<double>(i) * i;
    b += 2.0;
    d = 1.0 / (a * d + b);
    c = b + a / c;
    const std::complex<double> step = c * d;
    h *= step;
    if (std::abs(step - 1.0) < 2e-16) break;
  }
  h *= std::complex<double>(std::cos(x), -std::sin(x));  // E₁(ix)
  return {std::numbers::pi / 2 + h.imag(), -h.real()};
}

}  // namespace calx::special_functions
