// Checks of calx/special_functions/exponential_integrals.hpp against mpmath at 40 digits (make_astrophysics_fixtures.py),
// and by E_n's recurrence, Ei's zero and Si's limit.

#include <calx/special_functions/exponential_integrals.hpp>
#include <calx/verification/check.hpp>

#include "fixtures/astrophysics-reference.inc"

using namespace calx::special_functions;

int main() {
  calx::verification::Suite s;
  double w = 0;
  for (const auto& r : expint_reference) w = std::max(w, std::fabs(exponential_integral(static_cast<int>(r[0]), r[1]) / r[2] - 1));
  s.check("E_n(x), x from 10⁻⁶ to 400 (relative)", w, 4e-15);
  w = 0;
  for (const auto& r : ei_reference) w = std::max(w, std::fabs(exponential_integral_principal(r[0]) - r[1]) / std::max(1.0, std::fabs(r[1])));
  s.check("Ei(x), from −5 to 300", w, 2e-14);
  w = 0;
  for (const auto& r : sici_reference) { const auto v = sine_cosine_integrals(r[0]); w = std::max({w, std::fabs(v.sine - r[1]), std::fabs(v.cosine - r[2])}); }
  s.check("Si(x) and Ci(x), from 10⁻⁵ to 5000", w, 1e-15);
  w = 0;
  for (double x : {0.05, 0.7, 2.5, 9.0})
    for (int n = 1; n < 10; n++) w = std::max(w, std::fabs((std::exp(-x) - x * exponential_integral(n, x)) / n / exponential_integral(n + 1, x) - 1));
  s.check("n E_{n+1} = e^{−x} − x E_n", w, 1e-14);
  s.check("Ei's zero", exponential_integral_principal(0.372507410781366634), 1e-15);
  s.check("Si at infinity is π/2", sine_cosine_integrals(1e8).sine - std::numbers::pi / 2, 1.1e-8);
  return s.done();
}
