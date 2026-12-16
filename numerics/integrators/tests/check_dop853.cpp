// Checks of calx/integrators/dop853.hpp: its order on a problem with a known solution; its error against its
// tolerance on a Kepler orbit of eccentricity 0.6 carried for a thousand radians and back; its dense output,
// of order 7, between the steps; the Arenstorf orbit of the restricted three-body problem, which closes after
// the period Hairer, Nørsett and Wanner print (1993, §II.0, eq. 0.2); events: crossings in each direction,
// the start on a section ignored, none found; a run backwards in time.

#include <calx/integrators/dop853.hpp>
#include <calx/verification/check.hpp>

#include <numbers>

using namespace calx::integrators;

int main() {
  calx::verification::Suite s;
  auto kepler = [](double, const Vec<4>& x, Vec<4>& d) {
    const double r2 = x[0] * x[0] + x[1] * x[1], k = -1 / (r2 * std::sqrt(r2));
    d = {x[2], x[3], k * x[0], k * x[1]};
  };
  auto distance = [](const Vec<4>& a, const Vec<4>& b) {
    double m = 0;
    for (int i = 0; i < 4; i++) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
  };

  // Order: one step of h on x' = x cos t, x = exp(sin t): the local error is O(h⁹).
  {
    auto f = [](double t, const Vec<1>& x, Vec<1>& d) { d[0] = x[0] * std::cos(t); };
    double e[2], dense[2];
    for (int i = 0; i < 2; i++) {
      const double h = i ? 0.25 : 0.5;
      double worst = 0;
      auto watch = [&](const auto& st) {
        for (int j = 1; j < 8; j++) { const double t = h * j / 8; worst = std::max(worst, std::fabs(st.at(t)[0] - std::exp(std::sin(t)))); }
        return true;
      };
      Dop853Options o;
      o.absolute = o.relative = 1;  // one step
      o.first_step = h;
      const auto r = dop853<1>(f, 0, {1.0}, h, o, watch);
      e[i] = std::fabs(r.x[0] - std::exp(std::sin(h)));
      dense[i] = worst;
      s.require("one step taken", r.accepted == 1);
    }
    s.check("order 8 of the step (local order 9)", std::min(0.0, calx::verification::order(e[0], e[1]) - 8.5), 1e-300);
    s.check("order 7 of the dense output (local order 8)", std::min(0.0, calx::verification::order(dense[0], dense[1]) - 7.4), 1e-300);
  }
  // Kepler: e = 0.6, 100 periods, and back.
  const double ecc = 0.6;
  const Vec<4> x0{1 - ecc, 0, 0, std::sqrt((1 + ecc) / (1 - ecc))};
  Dop853Options tight;
  tight.absolute = tight.relative = 1e-13;
  {
    const double T = 200 * std::numbers::pi;
    const auto r = dop853<4>(kepler, 0, x0, T, tight);
    s.check("Kepler, e = 0.6: closed after 100 periods, as SciPy's DOP853 closes it (1.0e-7)", distance(r.x, x0), 2e-7);
    const auto b = dop853<4>(kepler, T, r.x, 0, tight);
    s.check("and returned by integrating backwards", distance(b.x, x0), 4e-7);
    s.check("the steps of 100 periods, against SciPy's 8754", static_cast<double>(r.accepted) - 8754, 10);
  }
  // Events: y = 0 crossed rising is periapsis, falling is apoapsis.
  {
    auto y = [](double, const Vec<4>& x) { return x[1]; };
    const auto a = dop853_until<4>(kepler, 0, x0, 100, y, Crossing::falling, tight);
    s.check("the falling crossing is the apoapsis at half a period", a.t - std::numbers::pi, 5e-12);
    s.check("its distance is 1 + e", a.x[0] + 1 + ecc, 1e-12);
    const auto p = dop853_until<4>(kepler, 0, x0, 100, y, Crossing::rising, tight, 1e-3);
    s.check("the rising crossing, the start on the section ignored, is a whole period", p.t - 2 * std::numbers::pi, 1e-11);
    const auto e = dop853_until<4>(kepler, 0, x0, 3, [](double, const Vec<4>& x) { return x[0] + 2; }, Crossing::either, tight);
    s.require("an event that does not happen is not found", !e.stopped && e.t == 3);
    const auto back = dop853_until<4>(kepler, 0, x0, -100, y, Crossing::either, tight, 1e-3);
    s.check("an event sought backwards in time", back.t + std::numbers::pi, 5e-12);
  }
  // Arenstorf's orbit.
  {
    const double mu = 0.012277471, mp = 1 - mu;
    auto f = [&](double, const Vec<4>& x, Vec<4>& d) {
      const double d1 = std::pow((x[0] + mu) * (x[0] + mu) + x[1] * x[1], 1.5), d2 = std::pow((x[0] - mp) * (x[0] - mp) + x[1] * x[1], 1.5);
      d = {x[2], x[3], x[0] + 2 * x[3] - mp * (x[0] + mu) / d1 - mu * (x[0] - mp) / d2, x[1] - 2 * x[2] - mp * x[1] / d1 - mu * x[1] / d2};
    };
    const Vec<4> a0{0.994, 0, 0, -2.00158510637908252240537862224};
    const auto r = dop853<4>(f, 0, a0, 17.0652165601579625588917206249, tight);
    s.check("Arenstorf's orbit closes at the published period (position)", std::max(std::fabs(r.x[0] - a0[0]), std::fabs(r.x[1])), 3e-8);
  }
  return s.done();
}
