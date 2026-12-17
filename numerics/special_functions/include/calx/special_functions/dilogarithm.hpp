// The dilogarithm of a real number, Li₂(x) = −∫₀ˣ ln(1 − t)/t dt = Σ xᵏ/k² for |x| ≤ 1 (Lewin 1981, Polylogarithms and
// Associated Functions, ch. 1), for x ≤ 1; Spence's function is Li₂(1 − x). Radiative corrections are full of it.
//
// The series in u = −ln(1 − x), Li₂(x) = Σ_n B_n uⁿ⁺¹/(n + 1)! with Bernoulli's numbers, converges for |u| < 2π and is used for
// −1 ≤ x ≤ ½, where |u| ≤ ln 2. The rest is led there by
//
//   Li₂(x) = π²/6 − ln x ln(1 − x) − Li₂(1 − x),  Li₂(x) = −π²/6 − ½ ln²(−x) − Li₂(1/x) for x < −1.
//
// Accuracy: a few units of the last place. Checks: tests/check_dilogarithm.cpp.

#pragma once

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace calx::special_functions {

inline double dilogarithm(double x) {
  constexpr double sixth = std::numbers::pi * std::numbers::pi / 6;
  if (!(x <= 1)) throw std::domain_error("dilogarithm: of a real number up to one");
  if (x == 1) return sixth;
  if (x < -1) { const double l = std::log(-x); return -sixth - 0.5 * l * l - dilogarithm(1 / x); }
  if (x > 0.5) return sixth - std::log(x) * std::log1p(-x) - dilogarithm(1 - x);
  const double u = -std::log1p(-x), u2 = u * u;
  // B_{2k}/(2k + 1)!, k = 1, 2, …
  constexpr double b[] = {1.0 / 36, -1.0 / 3600, 1.0 / 211680, -1.0 / 10886400, 1.0 / 526901760, -4.0647616451442255268e-11,
                          8.9216910204564525552e-13, -1.9939295860721075687e-14, 4.5189800296199181917e-16};
  double sum = 0;
  for (int k = 8; k >= 0; k--) sum = (sum + b[k]) * u2;
  return u * (1 + sum) - 0.25 * u2;
}

}  // namespace calx::special_functions
