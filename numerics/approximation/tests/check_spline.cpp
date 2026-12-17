// Checks of calx/approximation/spline.hpp and table.hpp: cubics reproduced by not-a-knot and clamped ends; the order of
// convergence, 4 with those ends and 2 at a natural one; derivatives and integrals; the few nodes for which the system
// degenerates; SciPy's CubicSpline on uneven nodes; Steffen's cubics monotone where the data are, with no extremum
// between nodes; the interval found on uneven nodes; arguments outside refused; the table against a function and its
// derivatives, missing entries refused.

#include <calx/approximation/table.hpp>
#include <calx/verification/check.hpp>

#include <numbers>

using namespace calx::approximation;

namespace {
template <class F>
std::vector<double> at(const std::vector<double>& x, F&& f) {
  std::vector<double> y;
  for (double v : x) y.push_back(f(v));
  return y;
}
std::vector<double> grid(double a, double b, std::size_t n) {
  std::vector<double> x(n);
  for (std::size_t i = 0; i < n; i++) x[i] = a + (b - a) * static_cast<double>(i) / static_cast<double>(n - 1);
  return x;
}
}  // namespace

int main() {
  calx::verification::Suite s;
  const std::vector<double> uneven{-1.0, -0.4, 0.1, 0.15, 0.9, 2.0, 2.2, 3.5};
  auto cubic = [](double x) { return 2 - x + 0.5 * x * x - 0.75 * x * x * x; };
  auto slope = [](double x) { return -1 + x - 2.25 * x * x; };
  auto primitive = [](double x) { return 2 * x - x * x / 2 + x * x * x / 6 - 0.1875 * x * x * x * x; };
  for (Ends e : {Ends::not_a_knot, Ends::clamped}) {
    const Spline p(uneven, at(uneven, cubic), e, slope(-1), slope(3.5));
    double v = 0, d = 0, c = 0, q = 0;
    for (double x = -1; x <= 3.5; x += 0.01) {
      v = std::max(v, std::fabs(p(x) - cubic(x)));
      d = std::max(d, std::fabs(p.derivative(x) - slope(x)));
      c = std::max(c, std::fabs(p.second_derivative(x) - (1 - 4.5 * x)));
      q = std::max(q, std::fabs(p.integral(-1, x) - (primitive(x) - primitive(-1))));
    }
    const std::string n = e == Ends::clamped ? "clamped" : "not a knot";
    s.check(n + ": a cubic reproduced", v, 1e-13);
    s.check(n + ": its slope", d, 1e-12);
    s.check(n + ": its second derivative", c, 1e-11);
    s.check(n + ": its integral", q, 1e-13);
  }
  // The order of convergence on exp(sin x).
  {
    auto f = [](double x) { return std::exp(std::sin(x)); };
    auto worst = [&](std::size_t n, Ends e) {
      const std::vector<double> x = grid(0.3, 4, n);
      const Spline p(x, at(x, f), e, std::cos(0.3) * f(0.3), std::cos(4.0) * f(4));
      double w = 0;
      for (int i = 0; i <= 2000; i++) { const double t = 0.3 + 3.7 * i / 2000; w = std::max(w, std::fabs(p(t) - f(t))); }
      return w;
    };
    using calx::verification::order;
    s.check("not a knot: order 4", order(worst(101, Ends::not_a_knot), worst(201, Ends::not_a_knot)) - 4, 0.15);
    s.check("clamped: order 4", order(worst(101, Ends::clamped), worst(201, Ends::clamped)) - 4, 0.15);
    s.check("natural: order 2, from the ends", order(worst(101, Ends::natural), worst(201, Ends::natural)) - 2, 0.15);
  }
  {
    const Spline line({0, 2}, {1, 5}), bend({0, 2}, {1, 5}, Ends::clamped, 0, 0), parabola({0, 1, 3}, {0, 1, 9});
    s.check("two nodes: a line", line(0.5) - 2, 1e-15);
    s.check("two nodes, clamped: the cubic of both slopes", bend.derivative(0) + bend.derivative(2) + bend(1) - 3, 1e-14);
    s.check("three nodes: the parabola", parabola(2) - 4, 1e-14);
  }
  {  // SciPy 1.15.3, CubicSpline(uneven, sin(uneven) with the jump added), not-a-knot and natural
    std::vector<double> y = at(uneven, [](double x) { return std::sin(x) + (x > 0.12 ? 1.0 : 0.0); });
    const Spline a(uneven, y), b(uneven, y, Ends::natural);
    const double x[4] = {-0.7, 0.12, 1.3, 3.0}, knot[4] = {1.8290660671289931, 0.5144260823635288, 0.9313170228016427, 0.18149097896390143}, natural[4] = {0.014692378139558537, 0.5119475933221463, 0.9454771933509295, 1.1066689853096237};
    double w = 0;
    for (int i = 0; i < 4; i++) w = std::max({w, std::fabs(a(x[i]) - knot[i]), std::fabs(b(x[i]) - natural[i])});
    s.check("SciPy's CubicSpline on uneven nodes, both ends", w, 1e-12);
    const Monotone m(uneven, y);
    double least = 1e300, jump = 0;
    for (double t = -1; t < 0.9; t += 1e-3) least = std::min(least, m.derivative(t));
    for (std::size_t i = 1; i + 1 < uneven.size(); i++) jump = std::max(jump, std::fabs(m.derivative(uneven[i] - 1e-11) - m.derivative(uneven[i] + 1e-11)));
    s.require("Steffen: rising wherever the data rise", least >= 0);
    s.check("Steffen: its slope continuous", jump, 1e-6);
    double lo = 1e300, hi = -1e300;
    for (double t = -1; t <= 3.5; t += 1e-3) { lo = std::min(lo, m(t)); hi = std::max(hi, m(t)); }
    s.check("Steffen: no value beyond the data's", std::max(hi - *std::max_element(y.begin(), y.end()), *std::min_element(y.begin(), y.end()) - lo), 1e-15);
    double largest = 0;
    for (double t = -1; t <= 3.5; t += 1e-3) largest = std::max(largest, b(t));
    s.require("where the spline overshoots them", largest > *std::max_element(y.begin(), y.end()) + 1e-3);
  }
  {
    auto f = [](double x) { return std::exp(std::sin(x)); };
    auto worst = [&](std::size_t n) {
      const std::vector<double> x = grid(-1.4, 1.4, n);
      const Monotone p(x, at(x, f));
      double w = 0;
      for (int i = 0; i <= 2000; i++) { const double t = -1.4 + 2.8 * i / 2000; w = std::max(w, std::fabs(p(t) - f(t))); }
      return w;
    };
    s.check("Steffen: order 3 where the data are monotone", std::min(0.0, calx::verification::order(worst(101), worst(201)) - 2.8), 1e-300);
  }
  int refused = 0;
  const Spline p({0, 1, 2}, {0, 1, 4});
  for (double x : {-0.1, 2.1, std::nan("")}) try { (void)p(x); } catch (const std::out_of_range&) { refused++; }
  try { Spline({0, 0, 1}, {0, 1, 2}); } catch (const std::invalid_argument&) { refused++; }
  s.require("outside the nodes, not a number, nodes that do not rise: refused", refused == 4);

  {
    auto f = [](double x, double y) { return std::exp(0.3 * x) * std::sin(y) + 0.2 * x * y; };
    auto build = [&](std::size_t n) {
      const std::vector<double> x = grid(0, 2, n), y = grid(0, 1.4, n + 4);
      std::vector<double> z;
      for (double a : x) for (double b : y) z.push_back(f(a, b));
      return Table(x, y, z);
    };
    auto worst = [&](const Table& t) {
      double v = 0, d = 0;
      for (double x = 0.03; x < 2; x += 0.07)
        for (double y = 0.02; y < 1.4; y += 0.05) {
          const TableValue q = t.value(x, y);
          v = std::max(v, std::fabs(q.z - f(x, y)));
          d = std::max({d, std::fabs(q.dx - 0.3 * std::exp(0.3 * x) * std::sin(y) - 0.2 * y), std::fabs(q.dy - std::exp(0.3 * x) * std::cos(y) - 0.2 * x)});
        }
      return std::array<double, 2>{v, d};
    };
    const auto a = worst(build(21)), b = worst(build(41));
    s.check("a table of 41 × 45 entries: its value", b[0], 1e-5);
    s.check("and its two slopes", b[1], 1e-3);
    s.check("order 3 in the spacing", std::min(0.0, calx::verification::order(a[0], b[0]) - 2.7), 1e-300);
    std::vector<double> z(16, 1.0);
    z[5] = std::nan("");  // (1, 1)
    const Table holed({0, 1, 2, 3}, {0, 1, 2, 3}, z);
    bool thrown = false;
    try { (void)holed(0.5, 0.5); } catch (const std::out_of_range&) { thrown = true; }
    s.require("a missing entry: its cells refused and the others read", thrown && !holed.holds(1.5, 1.5) && holed.holds(2.5, 2.5) && std::fabs(holed(2.5, 2.5) - 1) < 1e-15);
  }
  return s.done();
}
