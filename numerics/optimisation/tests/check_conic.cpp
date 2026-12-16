// Checks of calx/optimisation/conic.hpp: a linear program against the simplex method's answer; the projection
// of a point onto a second-order cone, in closed form; the least norm under equalities, against QR; the
// geometric median of points (Weiszfeld's optimality condition); 40 random feasible programs held to their
// certificate, weak duality and the cones; an infeasible program, reported.

#include <calx/linalg/qr.hpp>
#include <calx/optimisation/conic.hpp>
#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

using namespace calx::optimisation;
using calx::linalg::Rectangular;

int main() {
  calx::verification::Suite s;
  {
    // max 3x + 5y, x ≤ 4, 2y ≤ 12, 3x + 2y ≤ 18, x, y ≥ 0: (2, 6), 36.
    ConicProgram P;
    P.c = {-3, -5};
    P.G = Rectangular::from_rows({{1, 0}, {0, 2}, {3, 2}, {-1, 0}, {0, -1}});
    P.h = {4, 12, 18, 0, 0};
    P.nonnegative = 5;
    const auto r = solve_conic(P);
    s.require("a linear program: converged", r.converged);
    s.check("its vertex (2, 6)", std::hypot(r.x[0] - 2, r.x[1] - 6), 1e-7);
    s.check("its value 36", r.objective + 36, 1e-7);
  }
  {
    // min t, ‖x − a‖ ≤ t, ‖(x₂, x₃)‖ ≤ x₁ with a = (0, 3, 4): the projection is (2.5, 1.5, 2), t = 5/√2.
    ConicProgram P;
    P.c = {1, 0, 0, 0};
    P.G = Rectangular::from_rows({{-1, 0, 0, 0}, {0, -1, 0, 0}, {0, 0, -1, 0}, {0, 0, 0, -1}, {0, -1, 0, 0}, {0, 0, -1, 0}, {0, 0, 0, -1}});
    P.h = {0, 0, -3, -4, 0, 0, 0};
    P.cones = {4, 3};
    const auto r = solve_conic(P);
    s.check("the projection onto a cone: its distance 5/√2", r.objective - 5 / std::sqrt(2.0), 1e-8);
    s.check("and its point (2.5, 1.5, 2)", std::hypot(r.x[1] - 2.5, r.x[2] - 1.5, r.x[3] - 2), 1e-6);
  }
  calx::random::Stream g(20261217, 0, 0, 0);
  {
    // min ‖x‖ with A x = b.
    const std::size_t n = 8, p = 3;
    ConicProgram P;
    P.c.assign(n + 1, 0.0);
    P.c[0] = 1;
    P.A = Rectangular(p, n + 1);
    Rectangular At(n, p);
    for (std::size_t i = 0; i < p; i++) {
      P.b.push_back(g.normal());
      for (std::size_t j = 0; j < n; j++) At(j, i) = P.A(i, j + 1) = g.normal();
    }
    P.G = Rectangular(n + 1, n + 1);
    for (std::size_t i = 0; i <= n; i++) P.G(i, i) = -1;
    P.h.assign(n + 1, 0.0);
    P.cones = {n + 1};
    const auto r = solve_conic(P);
    const auto w = calx::linalg::multiply(calx::linalg::normal_inverse(calx::linalg::qr(At)), P.b);
    const auto x = calx::linalg::multiply(At, w);
    double e = 0;
    for (std::size_t i = 0; i < n; i++) e = std::max(e, std::fabs(x[i] - r.x[i + 1]));
    s.check("the least norm under equalities, against QR", e, 1e-7);
  }
  {
    // The point with the least sum of distances to five points: the unit vectors to them sum to 0.
    const double q[5][2] = {{0, 0}, {4, 0}, {5, 3}, {1, 4}, {2, 7}};
    ConicProgram P;
    P.c = {0, 0, 1, 1, 1, 1, 1};
    P.G = Rectangular(15, 7);
    P.h.assign(15, 0.0);
    for (int k = 0; k < 5; k++) {
      P.G(3 * k, 2 + k) = -1;
      P.G(3 * k + 1, 0) = P.G(3 * k + 2, 1) = -1;
      P.h[3 * k + 1] = -q[k][0];
      P.h[3 * k + 2] = -q[k][1];
      P.cones.push_back(3);
    }
    const auto r = solve_conic(P);
    double ux = 0, uy = 0;
    for (const auto& a : q) { const double d = std::hypot(r.x[0] - a[0], r.x[1] - a[1]); ux += (r.x[0] - a[0]) / d; uy += (r.x[1] - a[1]) / d; }
    s.check("a geometric median: its unit vectors sum to zero, to the root of the gap", std::hypot(ux, uy), 1e-4);
  }
  double worst = 0, outside = 0, violation = 0;
  int converged = 0, iterations = 0;
  for (int trial = 0; trial < 40; trial++) {
    const std::size_t n = 4 + trial % 9, p = trial % 3;
    ConicProgram P;
    P.nonnegative = trial % 5;
    P.cones = {static_cast<std::size_t>(2 + trial % 4), 5, 1, static_cast<std::size_t>(n + 1)};
    std::size_t m = P.nonnegative;
    for (auto q : P.cones) m += q;
    conic_detail::Cone K{P.nonnegative, P.cones};
    auto inside = [&] {
      std::vector<double> v(m);
      for (auto& x : v) x = g.normal();
      const double a = K.outside(v);
      const auto e = K.identity(m);
      for (std::size_t i = 0; i < m; i++) v[i] += (std::max(a, 0.0) + g.uniform()) * e[i];
      return v;
    };
    P.G = Rectangular(m, n);
    P.A = Rectangular(p, n);
    for (auto& x : P.G.a) x = g.normal();
    for (auto& x : P.A.a) x = g.normal();
    std::vector<double> x0(n), y0(p);
    for (auto& x : x0) x = g.normal();
    for (auto& y : y0) y = g.normal();
    const auto s0 = inside(), z0 = inside();  // both sides strictly feasible, so an optimum exists
    P.h = calx::linalg::multiply(P.G, x0);
    for (std::size_t i = 0; i < m; i++) P.h[i] += s0[i];
    P.b = p ? calx::linalg::multiply(P.A, x0) : std::vector<double>{};
    P.c = calx::linalg::multiply_transpose(P.G, z0);
    for (std::size_t j = 0; j < n; j++) {
      P.c[j] = -P.c[j];
      for (std::size_t i = 0; i < p; i++) P.c[j] -= P.A(i, j) * y0[i];
    }
    const auto r = solve_conic(P);
    converged += r.converged;
    iterations = std::max(iterations, r.iterations);
    const double dual = -conic_detail::dot(P.b, r.y) - conic_detail::dot(P.h, r.z);
    worst = std::max(worst, std::fabs(r.objective - dual) / std::max(1.0, std::fabs(dual)));
    outside = std::max({outside, K.outside(r.s), K.outside(r.z)});
    violation = std::max(violation, conic_detail::dot(P.c, r.x) - conic_detail::dot(P.c, x0));
  }
  s.require("40 random programs: all converged", converged == 40, std::to_string(converged));
  s.check("the primal and dual values agree", worst, 1e-7);
  s.check("s and z lie in the cone", std::max(0.0, outside), 0);
  s.check("no known feasible point does better", std::max(0.0, violation), 1e-7);
  s.check("the most iterations", iterations, 25);
  {
    ConicProgram P;
    P.c = {1};
    P.G = Rectangular::from_rows({{1}, {-1}});
    P.h = {-1, -1};  // x ≤ −1 and x ≥ 1
    P.nonnegative = 2;
    s.require("an infeasible program is reported as not converged", !solve_conic(P).converged);
  }
  return s.done();
}
