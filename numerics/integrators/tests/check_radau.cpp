// Checks of calx/integrators/radau.hpp: the parted basis diagonalises the method's A⁻¹; its order, 5 at the steps' ends
// and 4 between them; the stiffly accurate limit, a fast mode gone in one step; Robertson's kinetics to t = 10¹¹ against SciPy's
// Radau at tolerances of 1e-12 and with its mass kept; Van der Pol's relaxation oscillation at μ = 1000; Prothero and
// Robinson's problem, where the order of a stiff integrator falls; the Jacobian by differences against the caller's; a run backwards, one stopped, a tolerance for each component.

#include <calx/integrators/radau.hpp>
#include <calx/verification/check.hpp>

using namespace calx::integrators;
using calx::linalg::Matrix;

int main() {
  calx::verification::Suite s;
  {  // T diag(μ, [[α, β], [−β, α]]) T⁻¹ = A⁻¹, A the collocation matrix of the c's
    using namespace radau_detail;
    // A_ij = ∫₀^{c_i} ℓ_j
    Matrix V(3), M(3);
    for (int i = 0; i < 3; i++)
      for (int k = 0; k < 3; k++) { V(i, k) = std::pow(c[i], k); M(i, k) = std::pow(c[i], k + 1) / (k + 1); }
    // A V = M (the monomials integrated), so A⁻¹ = V M⁻¹
    const Matrix inverse = V * calx::linalg::solve(M, Matrix::identity(3));
    Matrix t(3), d(3), ti(3);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { t(i, j) = T[i][j]; ti(i, j) = TI[i][j]; }
    d(0, 0) = mu;
    d(1, 1) = d(2, 2) = mu_c.real();
    d(1, 2) = -mu_c.imag();
    d(2, 1) = mu_c.imag();
    const Matrix r = t * d * ti;
    double w = 0;
    for (int i = 0; i < 9; i++) w = std::max(w, std::fabs(r.a[i] - inverse.a[i]));
    s.check("the basis parts A⁻¹ into a real and a complex eigenvalue", w, 1e-12);
  }
  const StiffField gentle = [](double t, const std::vector<double>& y, std::vector<double>& d) { d[0] = y[0] * std::cos(t); };
  const StiffJacobian gentle_j = [](double t, const std::vector<double>&, Matrix& J) { J(0, 0) = std::cos(t); };
  {  // y' = −y with steps of one size: Newton's iteration is exact, and errors never refuse a step
    const StiffField decay = [](double, const std::vector<double>& y, std::vector<double>& d) { d[0] = -y[0]; };
    const StiffJacobian decay_j = [](double, const std::vector<double>&, Matrix& J) { J(0, 0) = -1; };
    double e[2], between[2];
    for (int i = 0; i < 2; i++) {
      RadauOptions o;
      o.absolute = 1;
      o.relative = 1e-3;
      o.first_step = o.maximum_step = i ? 0.2 : 0.4;
      between[i] = 0;
      const RadauResult r = radau(decay, decay_j, 0, {1}, 2, o, [&](const RadauStep& st) {
        for (int k = 1; k < 8; k++) { const double t = st.t0 + (st.t1 - st.t0) * k / 8; between[i] = std::max(between[i], std::fabs(st.at(t, 0) - std::exp(-t))); }
        return true;
      });
      e[i] = std::fabs(r.y[0] - std::exp(-2.0));
    }
    s.check("order 5 at the steps' ends", calx::verification::order(e[0], e[1]) - 5, 0.1);
    s.check("order 4 between them", calx::verification::order(between[0], between[1]) - 4, 0.3);
  }
  {
    const StiffField fast = [](double, const std::vector<double>& y, std::vector<double>& d) { d[0] = -1e8 * (y[0] - 1); };
    RadauOptions o;
    o.first_step = 1;
    o.absolute = o.relative = 1e-8;
    const RadauResult r = radau(fast, {}, 0, {0}, 1, o);
    s.check("y' = −10⁸ (y − 1): at rest after one unit of time", r.y[0] - 1, 1e-8);
  }
  const StiffField robertson = [](double, const std::vector<double>& y, std::vector<double>& d) {
    const double a = 0.04 * y[0], b = 1e4 * y[1] * y[2], c = 3e7 * y[1] * y[1];
    d[0] = -a + b;
    d[1] = a - b - c;
    d[2] = c;
  };
  const StiffJacobian robertson_j = [](double, const std::vector<double>& y, Matrix& J) {
    J(0, 0) = -0.04; J(0, 1) = 1e4 * y[2]; J(0, 2) = 1e4 * y[1];
    J(1, 0) = 0.04; J(1, 1) = -1e4 * y[2] - 6e7 * y[1]; J(1, 2) = -1e4 * y[1];
    J(2, 1) = 6e7 * y[1];
  };
  {
    RadauOptions o;
    o.relative = 1e-9;
    o.absolutes = {1e-12, 1e-16, 1e-12};
    const double at[3] = {40, 4e5, 1e11};
    const double reference[3][3] = {{0.7158270687194065, 9.185534764557791e-06, 0.28416374574583}, {0.004938274520980137, 1.984994087954498e-08, 0.9950617056290825}, {2.083340149099808e-08, 8.333360767928795e-14, 0.9999999791665206}};
    std::size_t steps = 0;
    for (int i = 0; i < 3; i++) {
      const RadauResult r = radau(robertson, robertson_j, 0, {1, 0, 0}, at[i], o);
      double w = 0;
      for (int k = 0; k < 3; k++) w = std::max(w, std::fabs(r.y[k] / reference[i][k] - 1));
      char name[80];
      std::snprintf(name, sizeof name, "Robertson's kinetics at t = %.0e, every species (relative)", at[i]);
      s.check(name, w, 1e-6);
      s.check("and its mass", r.y[0] + r.y[1] + r.y[2] - 1, 1e-12);
      steps = r.accepted;
    }
    s.require("eleven decades in fewer than 2000 steps at a tolerance of 10⁻⁹", steps < 2000, std::to_string(steps));
    const RadauResult d = radau(robertson, {}, 0, {1, 0, 0}, 4e5, o);
    s.check("its Jacobian by differences: the same at t = 4 × 10⁵ (relative)", d.y[0] / reference[1][0] - 1, 1e-6);
  }
  {
    const StiffField pol = [](double, const std::vector<double>& y, std::vector<double>& d) { d[0] = y[1]; d[1] = 1000 * (1 - y[0] * y[0]) * y[1] - y[0]; };
    RadauOptions o;
    o.relative = 1e-9;
    o.absolute = 1e-9;
    const RadauResult r = radau(pol, {}, 0, {2, 0}, 2000, o);
    s.check("Van der Pol at μ = 1000, t = 2000: the test set's 1.706167732170469", r.y[0] - 1.706167732170469, 1e-5);
  }
  {
    // Prothero and Robinson: y' = −10⁶ (y − sin t) + cos t, y = sin t
    const StiffField f = [](double t, const std::vector<double>& y, std::vector<double>& d) { d[0] = -1e6 * (y[0] - std::sin(t)) + std::cos(t); };
    const StiffJacobian j = [](double, const std::vector<double>&, Matrix& J) { J(0, 0) = -1e6; };
    RadauOptions o;
    o.relative = o.absolute = 1e-8;
    const RadauResult r = radau(f, j, 0, {0}, 10, o);
    s.check("Prothero and Robinson's problem, stiffness 10⁶", r.y[0] - std::sin(10.0), 1e-8);
  }
  {
    RadauOptions o;
    o.relative = o.absolute = 1e-10;
    const RadauResult a = radau(gentle, gentle_j, 0, {1}, 3, o), b = radau(gentle, gentle_j, 3, a.y, 0, o);
    s.check("forward and back", b.y[0] - 1, 1e-8);
    double seen = 0;
    const RadauResult c = radau(gentle, gentle_j, 0, {1}, 3, o, [&](const RadauStep& st) { seen = st.t1; return st.t1 < 1; });
    s.require("stopped by its observer", c.stopped && c.t == seen && c.t >= 1 && c.t < 3);
    s.check("the state there", c.y[0] - std::exp(std::sin(c.t)), 1e-9);
  }
  return s.done();
}
