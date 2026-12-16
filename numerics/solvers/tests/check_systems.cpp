// Checks of calx/solvers/systems.hpp: Newton's method on a square system with a known root; an
// underdetermined linear system's least-norm solution in one step; a point of a curve in space; a start whose
// full step diverges, held by the line search; no root, reported; Levenberg–Marquardt on Rosenbrock's
// residuals, on an exponential fitted to exact data, and on Meyer's problem (NIST's MGH10, certified values).

#include <calx/solvers/systems.hpp>
#include <calx/verification/check.hpp>

#include <array>

using namespace calx::solvers;
using V = std::vector<double>;

int main() {
  calx::verification::Suite s;
  {
    auto f = [](const V& x) { return V{x[0] * x[0] + x[1] * x[1] - 4, std::exp(x[0]) + x[1] - 1}; };
    const auto r = newton_system(f, {1, -1.7});
    s.require("a circle and an exponential: converged", r.converged);
    s.check("the root's residual", r.norm, 1e-12);
    s.check("the root (1.004168738…, −1.729637287…)", std::hypot(r.x[0] - 1.00416873847466, r.x[1] + 1.72963728702587), 1e-12);
  }
  {
    auto f = [](const V& x) { return V{x[0] + 2 * x[1] + 2 * x[2] - 9}; };
    const auto r = newton_system(f, {0, 0, 0});
    s.check("one equation in three unknowns: the least-norm point (1, 2, 2)", std::hypot(r.x[0] - 1, r.x[1] - 2, r.x[2] - 2), 1e-9);
  }
  {
    auto f = [](const V& x) { return V{x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - 1, x[0] - x[1]}; };
    const auto r = newton_system(f, {1, 2, 3});
    s.require("a point of a great circle: converged", r.converged && r.norm < 1e-12);
  }
  {
    auto f = [](const V& x) { return V{std::atan(x[0])}; };
    auto J = [](const V& x) { Rectangular j(1, 1); j(0, 0) = 1 / (1 + x[0] * x[0]); return j; };
    const auto r = newton_system(f, J, {10});  // Newton's full step diverges for |x| > 1.39
    s.check("atan from 10, where the full step diverges", r.x[0], 1e-12);
  }
  {
    const auto r = newton_system([](const V& x) { return V{x[0] * x[0] + 1}; }, {3});
    s.require("no root: not converged, not thrown", !r.converged);
  }
  {
    const auto r = levenberg_marquardt([](const V& x) { return V{10 * (x[1] - x[0] * x[0]), 1 - x[0]}; }, {-1.2, 1});
    s.require("Rosenbrock: converged", r.converged);
    s.check("Rosenbrock's minimum (1, 1)", std::hypot(r.x[0] - 1, r.x[1] - 1), 1e-9);
  }
  {
    auto res = [](const V& p) {
      V r;
      for (int i = 0; i < 20; i++) { const double t = 0.1 * i; r.push_back(p[0] * std::exp(-p[1] * t) + p[2] - (2.5 * std::exp(-1.3 * t) + 0.5)); }
      return r;
    };
    const auto r = levenberg_marquardt(res, {1, 1, 1});
    s.check("an exponential fitted to its own values", std::hypot(r.x[0] - 2.5, r.x[1] - 1.3, r.x[2] - 0.5), 1e-8);
  }
  {
    // NIST StRD, MGH10: y = β₁ exp(β₂/(x + β₃)), from its second start.
    const std::array<double, 16> y{34780, 28610, 23650, 19630, 16370, 13720, 11540, 9744, 8261, 7030, 6005, 5147, 4427, 3820, 3307, 2872};
    auto res = [&](const V& b) {
      V r;
      for (int i = 0; i < 16; i++) r.push_back(b[0] * std::exp(b[1] / (50 + 5 * i + b[2])) - y[i]);
      return r;
    };
    auto jac = [&](const V& b) {
      Rectangular J(16, 3);
      for (int i = 0; i < 16; i++) {
        const double d = 50 + 5 * i + b[2], e = std::exp(b[1] / d);
        J(i, 0) = e; J(i, 1) = b[0] * e / d; J(i, 2) = -b[0] * e * b[1] / (d * d);
      }
      return J;
    };
    const auto r = levenberg_marquardt(res, jac, {0.02, 4000, 250});
    s.check("NIST's MGH10: β₁", calx::verification::relative(r.x[0], 5.6096364710e-03), 1e-7);
    s.check("NIST's MGH10: β₂", calx::verification::relative(r.x[1], 6.1813463463e+03), 1e-8);
    s.check("NIST's MGH10: β₃", calx::verification::relative(r.x[2], 3.4522363462e+02), 1e-8);
    s.check("NIST's MGH10: the residual sum of squares", calx::verification::relative(2 * r.cost, 8.7945855171e+01), 1e-9);
  }
  return s.done();
}
