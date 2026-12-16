// The Runge–Kutta method of order 8 of Dormand and Prince with error estimates of orders 5 and 3 and a
// continuous extension of order 7 (DOP853), for x' = f(t, x) on vectors of fixed dimension (decision 0024).
//
// One step of h from (t, x): twelve stages k_i = f(t + c_i h, x + h Σ_j a_ij k_j) and x₁ = x + h Σ b_i k_i,
// with k₁₃ = f(t + h, x₁) the next step's first (Hairer, Nørsett and Wanner 1993, Solving Ordinary
// Differential Equations I, 2nd ed., §II.5 and II.10; the coefficients are those of Hairer's code dop853, as
// SciPy prints them). The error is |h| ‖e₅‖² / √(‖e₅‖² + 0.01 ‖e₃‖²), each component measured against
// absolute + relative · max(|x|, |x₁|), in the root mean square; a step is accepted below 1 and the next is
// h · 0.9 err^(−1/8), held between h/5 and 10 h.
//
// Dense output. Three more stages give a polynomial of degree 7 over the step, asked for only where a
// trajectory is read between its steps (at()), so that a run that reads none pays nothing.
//
// Events. dop853_until stops where g(t, x) crosses zero in a stated direction: g is sampled at four instants
// of every step on the dense output, and a change of sign closed on by Brent's method. A crossing entered
// and left between two samples is missed; `maximum_step` bounds that. A trajectory that starts on g = 0 (a
// section it has just crossed) is given `ignore_before`, so as not to find its own start.
//
// Time may run backwards (t₁ < t₀). f is called as f(t, x, dx).
//
// Checks: tests/check_dop853.cpp.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <calx/integrators/runge_kutta.hpp>
#include <calx/solvers/roots.hpp>

namespace calx::integrators {

namespace dop853_detail {
inline constexpr double A[16][16] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.05260015195876773, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.0197250569845379, 0.0591751709536137, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.02958758547680685, 0, 0.08876275643042054, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.2413651341592667, 0, -0.8845494793282861, 0.924834003261792, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.037037037037037035, 0, 0, 0.17082860872947386, 0.12546768756682242, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.037109375, 0, 0, 0.17025221101954405, 0.06021653898045596, -0.017578125, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.03709200011850479, 0, 0, 0.17038392571223998, 0.10726203044637328, -0.015319437748624402, 0.008273789163814023, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.6241109587160757, 0, 0, -3.3608926294469414, -0.868219346841726, 27.59209969944671, 20.154067550477894, -43.48988418106996, 0, 0, 0, 0, 0, 0, 0, 0},
    {0.47766253643826434, 0, 0, -2.4881146199716677, -0.590290826836843, 21.230051448181193, 15.279233632882423, -33.28821096898486, -0.020331201708508627, 0, 0, 0, 0, 0, 0, 0},
    {-0.9371424300859873, 0, 0, 5.186372428844064, 1.0914373489967295, -8.149787010746927, -18.52006565999696, 22.739487099350505, 2.4936055526796523, -3.0467644718982196, 0, 0, 0, 0, 0, 0},
    {2.273310147516538, 0, 0, -10.53449546673725, -2.0008720582248625, -17.9589318631188, 27.94888452941996, -2.8589982771350235, -8.87285693353063, 12.360567175794303, 0.6433927460157636, 0, 0, 0, 0, 0},
    {0.054293734116568765, 0, 0, 0, 0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, 0.3111643669578199, -0.1521609496625161, 0.20136540080403034, 0.04471061572777259, 0, 0, 0, 0},
    {0.056167502283047954, 0, 0, 0, 0, 0, 0.25350021021662483, -0.2462390374708025, -0.12419142326381637, 0.15329179827876568, 0.00820105229563469, 0.007567897660545699, -0.008298, 0, 0, 0},
    {0.03183464816350214, 0, 0, 0, 0, 0.028300909672366776, 0.053541988307438566, -0.05492374857139099, 0, 0, -0.00010834732869724932, 0.0003825710908356584, -0.00034046500868740456, 0.1413124436746325, 0, 0},
    {-0.42889630158379194, 0, 0, 0, 0, -4.697621415361164, 7.683421196062599, 4.06898981839711, 0.3567271874552811, 0, 0, 0, -0.0013990241651590145, 2.9475147891527724, -9.15095847217987, 0}};
inline constexpr double C[16] = {0, 0.05260015195876773, 0.0789002279381516, 0.1183503419072274, 0.2816496580927726, 0.3333333333333333, 0.25, 0.3076923076923077, 0.6512820512820513, 0.6, 0.8571428571428571, 1.0, 1.0, 0.1, 0.2, 0.7777777777777778};
inline constexpr double E3[13] = {-0.18980075407240762, 0, 0, 0, 0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, -0.4226823213237919, -0.1521609496625161, 0.20136540080403034, 0.02265179219836082, 0};
inline constexpr double E5[13] = {0.01312004499419488, 0, 0, 0, 0, -1.2251564463762044, -0.4957589496572502, 1.6643771824549864, -0.35032884874997366, 0.3341791187130175, 0.08192320648511571, -0.022355307863886294, 0};
inline constexpr double D[4][16] = {
    {-8.428938276109013, 0, 0, 0, 0, 0.5667149535193777, -3.0689499459498917, 2.38466765651207, 2.117034582445028, -0.871391583777973, 2.2404374302607883, 0.6315787787694688, -0.08899033645133331, 18.148505520854727, -9.194632392478356, -4.436036387594894},
    {10.427508642579134, 0, 0, 0, 0, 242.28349177525817, 165.20045171727028, -374.5467547226902, -22.113666853125306, 7.733432668472264, -30.674084731089398, -9.332130526430229, 15.697238121770845, -31.139403219565178, -9.35292435884448, 35.81684148639408},
    {19.985053242002433, 0, 0, 0, 0, -387.0373087493518, -189.17813819516758, 527.8081592054236, -11.57390253995963, 6.8812326946963, -1.0006050966910838, 0.7777137798053443, -2.778205752353508, -60.19669523126412, 84.32040550667716, 11.99229113618279},
    {-25.69393346270375, 0, 0, 0, 0, -154.18974869023643, -231.5293791760455, 357.6391179106141, 93.40532418362432, -37.45832313645163, 104.0996495089623, 29.8402934266605, -43.53345659001114, 96.32455395918828, -39.17726167561544, -149.72683625798564}};
}  // namespace dop853_detail

struct Dop853Options {
  double absolute = 1e-12, relative = 1e-12;
  double first_step = 0;  // 0: chosen from f (Hairer, Nørsett and Wanner, §II.4)
  double maximum_step = std::numeric_limits<double>::infinity();
  std::size_t maximum_steps = 1000000;
};

// One accepted step, readable anywhere within it.
template <std::size_t N, class F>
class Dop853Step {
 public:
  double t0 = 0, t1 = 0;
  Vec<N> x0{}, x1{};

  // The state at t in [t0, t1], of order 7.
  Vec<N> at(double t) const {
    if (!dense_) extend();
    const double h = t1 - t0, s = (t - t0) / h;
    Vec<N> y{};
    for (int i = 6; i >= 0; i--) {
      const double w = (6 - i) % 2 == 0 ? s : 1 - s;
      for (std::size_t n = 0; n < N; n++) y[n] = (y[n] + c_[i][n]) * w;
    }
    for (std::size_t n = 0; n < N; n++) y[n] += x0[n];
    return y;
  }

 private:
  template <std::size_t M, class G, class O>
  friend struct Dop853Driver;
  F* f_ = nullptr;
  mutable std::array<Vec<N>, 16> k_{};
  mutable std::array<Vec<N>, 7> c_{};
  mutable bool dense_ = false;

  void extend() const {
    using namespace dop853_detail;
    const double h = t1 - t0;
    for (int s = 13; s < 16; s++) {
      Vec<N> y = x0;
      for (int j = 0; j < s; j++)
        if (A[s][j] != 0)
          for (std::size_t n = 0; n < N; n++) y[n] += h * A[s][j] * k_[j][n];
      (*f_)(t0 + C[s] * h, y, k_[s]);
    }
    for (std::size_t n = 0; n < N; n++) {
      const double dy = x1[n] - x0[n];
      c_[0][n] = dy;
      c_[1][n] = h * k_[0][n] - dy;
      c_[2][n] = 2 * dy - h * (k_[12][n] + k_[0][n]);
      for (int i = 0; i < 4; i++) {
        double q = 0;
        for (int j = 0; j < 16; j++) q += D[i][j] * k_[j][n];
        c_[3 + i][n] = h * q;
      }
    }
    dense_ = true;
  }
};

template <std::size_t N>
struct Dop853Result {
  double t = 0;
  Vec<N> x{};
  std::size_t accepted = 0, rejected = 0;
  bool stopped = false;  // the observer asked to stop (dop853_until: the event was found)
};

template <std::size_t N, class F, class Observer>
struct Dop853Driver {
  static Dop853Result<N> run(F& f, double t0, const Vec<N>& x0, double t1, const Dop853Options& o, Observer& observe) {
    using namespace dop853_detail;
    Dop853Result<N> out;
    out.t = t0;
    out.x = x0;
    if (t1 == t0) return out;
    const double dir = t1 > t0 ? 1 : -1, span = std::fabs(t1 - t0);
    Dop853Step<N, F> step;
    step.f_ = &f;
    auto& k = step.k_;
    f(t0, x0, k[0]);
    auto scaled = [&](const Vec<N>& v, const Vec<N>& x) {
      double s = 0;
      for (std::size_t n = 0; n < N; n++) { const double q = v[n] / (o.absolute + o.relative * std::fabs(x[n])); s += q * q; }
      return std::sqrt(s / static_cast<double>(N));
    };
    double h = o.first_step;
    if (!(h > 0)) {
      const double d0 = scaled(x0, x0), d1 = scaled(k[0], x0);
      const double h0 = d0 < 1e-5 || d1 < 1e-5 ? 1e-6 * span : std::min(0.01 * d0 / d1, span);
      Vec<N> y, g;
      for (std::size_t n = 0; n < N; n++) y[n] = x0[n] + dir * h0 * k[0][n];
      f(t0 + dir * h0, y, g);
      for (std::size_t n = 0; n < N; n++) g[n] -= k[0][n];
      const double d2 = scaled(g, x0) / h0, m = std::max(d1, d2);
      h = std::min(100 * h0, m <= 1e-15 ? std::max(1e-6 * span, 1e-3 * h0) : std::pow(0.01 / m, 1.0 / 8));
    }
    h = std::min({h, o.maximum_step, span});
    bool rejected = false;
    for (std::size_t it = 0; it < o.maximum_steps; it++) {
      const double left = std::fabs(t1 - out.t);
      const bool last = h >= left * (1 - 1e-14);
      if (last) h = left;
      if (!last && h < 16 * std::numeric_limits<double>::epsilon() * std::fabs(out.t)) throw std::runtime_error("calx::integrators::dop853: the step fell below rounding");
      const double hs = dir * h;
      Vec<N> y;
      for (int s = 1; s < 13; s++) {
        y = out.x;
        for (int j = 0; j < s; j++)
          if (A[s][j] != 0)
            for (std::size_t n = 0; n < N; n++) y[n] += hs * A[s][j] * k[j][n];
        f(s == 12 && last ? t1 : out.t + C[s] * hs, y, k[s]);  // row 12 of A is b: y is then x₁
      }
      double e5 = 0, e3 = 0;
      for (std::size_t n = 0; n < N; n++) {
        double a = 0, b = 0;
        for (int j = 0; j < 13; j++) { a += E5[j] * k[j][n]; b += E3[j] * k[j][n]; }
        const double sc = o.absolute + o.relative * std::max(std::fabs(out.x[n]), std::fabs(y[n]));
        e5 += a * a / (sc * sc);
        e3 += b * b / (sc * sc);
      }
      const double err = e5 == 0 && e3 == 0 ? 0 : h * e5 / std::sqrt((e5 + 0.01 * e3) * static_cast<double>(N));
      if (!(err < 1)) {
        out.rejected++;
        rejected = true;
        h *= std::isfinite(err) ? std::max(0.2, 0.9 * std::pow(err, -1.0 / 8)) : 0.2;
        continue;
      }
      step.t0 = out.t;
      step.x0 = out.x;
      step.t1 = last ? t1 : out.t + hs;
      step.x1 = y;
      step.dense_ = false;
      out.accepted++;
      out.t = step.t1;
      out.x = y;
      if (!observe(step)) { out.stopped = true; return out; }
      if (last) return out;
      k[0] = k[12];
      double grow = err == 0 ? 10 : std::min(10.0, std::max(0.2, 0.9 * std::pow(err, -1.0 / 8)));
      if (rejected) grow = std::min(1.0, grow);
      rejected = false;
      h = std::min(h * grow, o.maximum_step);
    }
    throw std::runtime_error("calx::integrators::dop853: too many steps");
  }
};

// From (t0, x0) to t1, every accepted step shown to observe(step), which returns false to stop.
template <std::size_t N, class F, class Observer>
inline Dop853Result<N> dop853(F&& f, double t0, const Vec<N>& x0, double t1, const Dop853Options& o, Observer&& observe) {
  using G = std::remove_reference_t<F>;
  using O = std::remove_reference_t<Observer>;
  return Dop853Driver<N, G, O>::run(f, t0, x0, t1, o, observe);
}
template <std::size_t N, class F>
inline Dop853Result<N> dop853(F&& f, double t0, const Vec<N>& x0, double t1, const Dop853Options& o = {}) {
  auto all = [](const auto&) { return true; };
  return dop853<N>(f, t0, x0, t1, o, all);
}

enum class Crossing { rising, falling, either };

// From (t0, x0) toward t1, stopping at the first crossing of g(t, x) = 0 in the direction asked, later (along
// the motion) than `ignore_before` after t0. `stopped` says whether one was found.
template <std::size_t N, class F, class G>
inline Dop853Result<N> dop853_until(F&& f, double t0, const Vec<N>& x0, double t1, G&& g, Crossing crossing = Crossing::either, const Dop853Options& o = {},
                                    double ignore_before = 0) {
  double previous = g(t0, x0), t_event = 0;
  bool armed = ignore_before <= 0 && previous != 0;
  Vec<N> x_event{};
  auto watch = [&](const auto& step) {
    const double h = step.t1 - step.t0;
    double ta = step.t0;
    for (int s = 1; s <= 4; s++) {
      const double tb = s == 4 ? step.t1 : step.t0 + h * s / 4;
      const double gb = g(tb, s == 4 ? step.x1 : step.at(tb));
      if (armed && ((previous < 0 && gb >= 0 && crossing != Crossing::falling) || (previous > 0 && gb <= 0 && crossing != Crossing::rising))) {
        t_event = calx::solvers::brent([&](double t) { return t == ta ? previous : g(t, step.at(t)); }, ta, tb, 1e-15 * std::max(std::fabs(ta), std::fabs(tb))).x;
        x_event = step.at(t_event);
        return false;
      }
      if (std::fabs(tb - t0) >= ignore_before && gb != 0) armed = true;
      previous = gb;
      ta = tb;
    }
    return true;
  };
  auto r = dop853<N>(f, t0, x0, t1, o, watch);
  if (r.stopped) { r.t = t_event; r.x = x_event; }
  return r;
}

}  // namespace calx::integrators
