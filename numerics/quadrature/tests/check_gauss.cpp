// Checks of calx/quadrature/gauss.hpp: Gauss–Legendre exact to degree 2n − 1 and not beyond, its nodes of order 5 as
// tabulated, 1000 nodes; Gauss–Laguerre and Gauss–Hermite on monomials, exact to the same degree; tanh–sinh on integrands
// singular at their ends, and the distance from the end it hands over; half lines, algebraic and exponential; what does
// not converge says so.

#include <calx/quadrature/gauss.hpp>
#include <calx/verification/check.hpp>

using namespace calx::quadrature;

int main() {
  calx::verification::Suite s;
  {
    const Rule r = gauss_legendre(5);
    s.check("order 5: the node (1/3)√(5 + 2√(10/7))", r.x[4] - std::sqrt(5 + 2 * std::sqrt(10.0 / 7)) / 3, 1e-15);
    s.check("and its weight (322 − 13√70)/900", r.w[4] - (322 - 13 * std::sqrt(70.0)) / 900, 1e-15);
    double w = 0;
    for (std::size_t n = 1; n <= 24; n++) {
      const Rule q = gauss_legendre(n);
      for (std::size_t d = 0; d < 2 * n; d++) w = std::max(w, std::fabs(q([&](double x) { return std::pow(x, static_cast<double>(d)); }) - (d % 2 ? 0 : 2.0 / static_cast<double>(d + 1))));
    }
    s.check("degree 2n − 1 exact for n to 24", w, 1e-14);
    s.require("degree 2n is not", std::fabs(r([](double x) { return std::pow(x, 10); }) - 2.0 / 11) > 1e-4);
    const Rule big = gauss_legendre(1000);
    double sum = 0;
    for (double v : big.w) sum += v;
    s.check("1000 nodes: the weights' sum", sum - 2, 1e-13);
    s.check("and ∫₀^{20} cos on them", big.on(0, 20, [](double x) { return std::cos(x); }) - std::sin(20.0), 1e-13);
  }
  {
    double w = 0, h = 0;
    for (double alpha : {0.0, 0.5, 2.0}) {
      const Rule q = gauss_laguerre(12, alpha);
      for (int d = 0; d < 24; d++) w = std::max(w, std::fabs(q([&](double x) { return std::pow(x, d); }) / std::tgamma(alpha + d + 1) - 1));
    }
    const Rule q = gauss_hermite(12);
    for (int d = 0; d < 24; d += 2) h = std::max(h, std::fabs(q([&](double x) { return std::pow(x, d); }) / std::tgamma(0.5 * (d + 1)) - 1));
    s.check("Gauss–Laguerre, 12 nodes, α = 0, ½, 2: degree 23 exact (relative)", w, 1e-12);
    s.check("Gauss–Hermite, 12 nodes: degree 23 exact (relative)", h, 1e-13);
  }
  {
    const Estimate a = tanh_sinh([](double x, double) { return 1 / std::sqrt(x); }, 0, 1);
    s.check("∫₀¹ x^{−1/2} = 2", a.value - 2, 1e-13);
    const Estimate b = tanh_sinh([](double x, double d) { return std::log(x < 0.5 ? d : x) * std::pow(x < 0.5 ? 1 - d : d, -0.75); }, 0, 1);
    s.check("∫₀¹ ln x (1 − x)^{−3/4} = 4(ψ(1) − ψ(5/4)), singular at both ends", b.value - (-1.39904852610106981), 1e-12);
    s.require("both converged", a.converged && b.converged);
    const Estimate c = half_line([](double x, double) { return 1 / (1 + x * x); }, 0);
    s.check("∫₀^∞ dx/(1 + x²) = π/2", c.value - std::numbers::pi / 2, 1e-13);
    const Estimate d = half_line([](double x, double) { return x * x * x / std::expm1(x); }, 0, Tail::exponential);
    s.check("∫₀^∞ x³/(e^x − 1) = π⁴/15", d.value - std::pow(std::numbers::pi, 4) / 15, 1e-12);
    const Estimate e = half_line([](double x, double) { return std::cos(x); }, 0);
    s.require("∫₀^∞ cos x does not converge, and says so", !e.converged);
  }
  return s.done();
}
