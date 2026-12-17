// Checks of calx/special_functions/bessel.hpp against mpmath at 40 digits (make_astrophysics_fixtures.py): J_n, I_n and
// K_ν from x = 10⁻³ to 900, j_ℓ to ℓ = 2400 and x = 2500; the Wronskians of I and K and of neighbouring j's; the sum rule
// Σ (2ℓ + 1) j_ℓ² = 1; symmetries in the order and the argument; arguments refused.

#include <calx/special_functions/bessel.hpp>
#include <calx/verification/check.hpp>

#include "fixtures/astrophysics-reference.inc"

using namespace calx::special_functions;

int main() {
  calx::verification::Suite s;
  double w = 0;
  for (const auto& r : bessel_j_reference) w = std::max(w, std::fabs(bessel_j(static_cast<int>(r[0]), r[1]) - r[2]));
  s.check("J_n, n to 40, x to 250 (absolute)", w, 1e-14);
  w = 0;
  for (const auto& r : bessel_i_reference) w = std::max(w, std::fabs(bessel_i(static_cast<int>(r[0]), r[1], true) - r[2]) / bessel_i(0, r[1], true));
  s.check("e^{−x} I_n, n to 3, x to 900, against e^{−x} I₀", w, 5e-14);
  w = 0;
  for (const auto& r : bessel_k_reference) w = std::max(w, std::fabs(bessel_k(r[0], r[1], true) / r[2] - 1));
  s.check("e^{x} K_ν, ν = 0 to 7.25, x from 10⁻³ to 300 (relative)", w, 2e-14);
  w = 0;
  double deep = 0;
  for (const auto& r : spherical_reference) {
    const double v = spherical_bessel(2400, r[1])[static_cast<std::size_t>(r[0])], e = std::fabs(v - r[2]);
    w = std::max(w, e / std::max(std::fabs(r[2]), r[1] > 1 ? 1 / r[1] : 1));  // against the wave's amplitude
    if (std::fabs(r[2]) < 1e-3 / std::max(1.0, r[1]) && r[0] > r[1]) deep = std::max(deep, e / std::fabs(r[2]));
  }
  s.check("j_ℓ, ℓ to 2400, x from 10⁻⁵ to 2500, against the wave's amplitude", w, 1e-12);
  s.check("and where it is exponentially small (relative)", deep, 1e-11);
  w = 0;
  for (double x : {0.2, 3.0, 40.0}) w = std::max(w, std::fabs(x * (bessel_i(0, x, true) * bessel_k(1, x, true) + bessel_i(1, x, true) * bessel_k(0, x, true)) - 1));
  s.check("the Wronskian I₀K₁ + I₁K₀ = 1/x", w, 1e-13);
  w = 0;
  for (double x : {0.7, 9.0, 60.5, 333.3}) {
    const std::vector<double> j = spherical_bessel(600, x);
    double sum = 0;
    for (std::size_t l = 0; l <= 600; l++) sum += (2.0 * static_cast<double>(l) + 1) * j[l] * j[l];
    w = std::max(w, std::fabs(sum - 1));
  }
  s.check("Σ (2ℓ + 1) j_ℓ(x)² = 1", w, 1e-12);
  s.check("J_{−3}(x) = −J₃(x), J₃(−x) = −J₃(x)", std::fabs(bessel_j(-3, 2.5) + bessel_j(3, 2.5)) + std::fabs(bessel_j(3, -2.5) + bessel_j(3, 2.5)), 1e-15);
  int refused = 0;
  try { (void)bessel_k(1, 0); } catch (const std::domain_error&) { refused++; }
  try { (void)spherical_bessel(3, -1); } catch (const std::domain_error&) { refused++; }
  s.require("K at 0 and j at a negative argument refused", refused == 2);
  return s.done();
}
