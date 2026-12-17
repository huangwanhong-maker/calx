// Checks of calx's dilogarithm against mpmath's polylog (30 digits) and its functional equations.

#include <algorithm>
#include <cmath>
#include <numbers>

#include <calx/special_functions/dilogarithm.hpp>
#include <calx/verification/check.hpp>

int main() {
  using calx::special_functions::dilogarithm;
  calx::verification::Suite s;
  constexpr double pi = std::numbers::pi;
  const double table[][2] = {{0.9, 1.299714723004958782}, {0.3, 0.32612951007547605633}, {-0.7, -0.60515840233770525031}, {-5, -2.74927912606080829},
                             {-1000, -25.502475813889968833}, {0.999999, 1.6449192513305103149}, {1e-9, 1.0000000002500000624e-9}};
  double worst = 0;
  for (const auto& [x, v] : table) worst = std::max(worst, std::abs(dilogarithm(x) / v - 1));
  s.check("against mpmath at seven numbers", worst, 1e-15);
  s.check("at one, π²/6", dilogarithm(1) - pi * pi / 6, 1e-16);
  s.check("at minus one, −π²/12", dilogarithm(-1) + pi * pi / 12, 5e-16);
  s.check("at a half, π²/12 − ½ ln²2", dilogarithm(0.5) - pi * pi / 12 + 0.5 * std::log(2) * std::log(2), 3e-16);
  worst = 0;
  for (double x = -0.99; x < 1; x += 0.0173) worst = std::max(worst, std::abs(dilogarithm(x) + dilogarithm(-x) - 0.5 * dilogarithm(x * x)));
  s.check("Li₂(x) + Li₂(−x) = ½ Li₂(x²)", worst, 1e-15);
  worst = 0;
  for (double x = -30; x < 0; x += 0.37) {
    const double l = std::log1p(-x);
    worst = std::max(worst, std::abs(dilogarithm(x) + dilogarithm(x / (x - 1)) + 0.5 * l * l));
  }
  s.check("Landen: Li₂(x) + Li₂(x/(x − 1)) = −½ ln²(1 − x)", worst, 1e-14);
  return s.done();
}
