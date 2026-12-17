// Radau IIA of order 5 for stiff systems y' = f(t, y) of any dimension (decision 0025).
//
// The method is collocation at c = ((4 − √6)/10, (4 + √6)/10, 1): L-stable, stiffly accurate, of classical order 5 and
// stage order 3 (Hairer and Wanner 1996, Solving Ordinary Differential Equations II, 2nd ed., §IV.5 and IV.8). The
// stages Z_i = Y_i − y₀ solve Z = h (A ⊗ I) F(Y). The inverse of A has one real eigenvalue and one complex pair, so a
// change of basis parts the 3n × 3n Newton system into one real and one complex system of order n:
//   (μ/h I − J) δ = …,   ((μ_c/h) I − J) δ_c = …
// with the Jacobian J of f taken at the step's beginning and kept while Newton's iteration contracts well. The error is
// estimated by an embedded formula of order 3, filtered through (μ/h I − J)⁻¹ so that stiff components do not dominate
// it, and the step is chosen by Gustafsson's predictive controller. Between its ends a step is read from the collocation
// polynomial, of degree 3, whose error O(h⁴) is not controlled: a caller that reads a solution between the steps bounds
// them by maximum_step.
//
// It serves systems whose fast motions are damped: nuclear and chemical networks, ionisation, the hierarchies of
// radiation. Its cost is one real and one complex LU factorisation of order n when h or J changes.
//
// J is given by the caller, or taken by forward differences. Tolerances: absolute (one for every component, or one for
// each) and relative, in the root mean square. The run stops when observe(step) answers false.
//
// Checks: tests/check_radau.cpp.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include <calx/linalg/dense.hpp>

namespace calx::integrators {

using StiffField = std::function<void(double, const std::vector<double>&, std::vector<double>&)>;
using StiffJacobian = std::function<void(double, const std::vector<double>&, calx::linalg::Matrix&)>;

struct RadauOptions {
  double relative = 1e-6;
  double absolute = 1e-9;
  std::vector<double> absolutes;  // one for each component; empty: `absolute` for all
  double first_step = 0;          // 0: chosen from f
  double maximum_step = std::numeric_limits<double>::infinity();
  std::size_t maximum_steps = 1000000;
};

// One accepted step, readable anywhere within it.
struct RadauStep {
  double t0 = 0, t1 = 0;
  std::vector<double> y0, y1;
  std::array<std::vector<double>, 3> q;  // y(t0 + s h) = y0 + q₀ s + q₁ s² + q₂ s³
  std::vector<double> at(double t) const {
    const double s = (t - t0) / (t1 - t0);
    std::vector<double> y(y0);
    for (std::size_t i = 0; i < y.size(); i++) y[i] += s * (q[0][i] + s * (q[1][i] + s * q[2][i]));
    return y;
  }
  double at(double t, std::size_t i) const {
    const double s = (t - t0) / (t1 - t0);
    return y0[i] + s * (q[0][i] + s * (q[1][i] + s * q[2][i]));
  }
};

struct RadauResult {
  double t = 0;
  std::vector<double> y;
  std::size_t accepted = 0, rejected = 0, evaluations = 0, jacobians = 0, factorisations = 0;
  bool stopped = false;
};

namespace radau_detail {

inline const double s6 = std::sqrt(6.0);
inline const double c[3] = {(4 - s6) / 10, (4 + s6) / 10, 1};
inline const double e[3] = {(-13 - 7 * s6) / 3, (-13 + 7 * s6) / 3, -1.0 / 3};
// The eigenvalues of A⁻¹ and the matrices that part it: A⁻¹ = T diag(μ, [[α, −β], [β, α]]) T⁻¹ (Hairer and Wanner,
// §IV.8, eq. 8.11 and the code RADAU5).
inline const double mu = 3 + std::cbrt(9.0) - std::cbrt(3.0);
inline const std::complex<double> mu_c{3 + 0.5 * (std::cbrt(3.0) - std::cbrt(9.0)), -0.5 * (std::pow(3.0, 5.0 / 6) + std::pow(3.0, 7.0 / 6))};
inline constexpr double T[3][3] = {{0.09443876248897524, -0.14125529502095421, 0.03002919410514742}, {0.25021312296533332, 0.20412935229379994, -0.38294211275726192}, {1, 1, 0}};
inline constexpr double TI[3][3] = {{4.17871859155190428, 0.32768282076106237, 0.52337644549944951},
                                    {-4.17871859155190428, -0.32768282076106237, 0.47662355450055044},
                                    {0.50287263494578682, -2.57192694985560522, 0.59603920482822492}};
// The collocation polynomial's coefficients on the stages.
inline const double P[3][3] = {{13.0 / 3 + 7 * s6 / 3, -23.0 / 3 - 22 * s6 / 3, 10.0 / 3 + 5 * s6}, {13.0 / 3 - 7 * s6 / 3, -23.0 / 3 + 22 * s6 / 3, 10.0 / 3 - 5 * s6}, {1.0 / 3, -8.0 / 3, 10.0 / 3}};

// LU with partial pivoting of (shift·I − J), real or complex, kept for many solves. Entries that are zero in a
// multiplier's row are skipped, so a sparse system costs less.
template <class Scalar>
class Factor {
 public:
  bool build(const calx::linalg::Matrix& J, Scalar shift) {
    n_ = J.n;
    a_.resize(n_ * n_);
    for (std::size_t i = 0; i < n_ * n_; i++) a_[i] = -J.a[i];
    for (std::size_t i = 0; i < n_; i++) a_[i * n_ + i] += shift;
    p_.resize(n_);
    for (std::size_t k = 0; k < n_; k++) {
      std::size_t p = k;
      double best = std::abs(a_[k * n_ + k]);
      for (std::size_t r = k + 1; r < n_; r++)
        if (const double v = std::abs(a_[r * n_ + k]); v > best) { best = v; p = r; }
      if (!(best > 0) || !std::isfinite(best)) return false;
      p_[k] = p;
      if (p != k) std::swap_ranges(a_.begin() + static_cast<std::ptrdiff_t>(k * n_), a_.begin() + static_cast<std::ptrdiff_t>((k + 1) * n_), a_.begin() + static_cast<std::ptrdiff_t>(p * n_));
      const Scalar inverse = Scalar(1) / a_[k * n_ + k];
      const Scalar* from = &a_[k * n_];
      for (std::size_t r = k + 1; r < n_; r++) {
        Scalar* row = &a_[r * n_];
        if (row[k] == Scalar(0)) continue;
        const Scalar m = row[k] *= inverse;
        for (std::size_t j = k + 1; j < n_; j++) row[j] -= m * from[j];
      }
    }
    return true;
  }
  void solve(std::vector<Scalar>& b) const {
    for (std::size_t k = 0; k < n_; k++)
      if (p_[k] != k) std::swap(b[k], b[p_[k]]);
    for (std::size_t i = 1; i < n_; i++) {
      Scalar s = b[i];
      for (std::size_t j = 0; j < i; j++) s -= a_[i * n_ + j] * b[j];
      b[i] = s;
    }
    for (std::size_t i = n_; i-- > 0;) {
      Scalar s = b[i];
      for (std::size_t j = i + 1; j < n_; j++) s -= a_[i * n_ + j] * b[j];
      b[i] = s / a_[i * n_ + i];
    }
  }

 private:
  std::size_t n_ = 0;
  std::vector<Scalar> a_;
  std::vector<std::size_t> p_;
};

}  // namespace radau_detail

// From (t0, y0) to t1, every accepted step shown to observe(step).
template <class Observer>
inline RadauResult radau(const StiffField& f, const StiffJacobian& jacobian, double t0, std::vector<double> y0, double t1, const RadauOptions& o, Observer&& observe) {
  using namespace radau_detail;
  const std::size_t n = y0.size();
  if (!o.absolutes.empty() && o.absolutes.size() != n) throw std::invalid_argument("calx::integrators::radau: one absolute tolerance for each component");
  RadauResult out;
  out.t = t0;
  out.y = std::move(y0);
  if (t1 == t0 || n == 0) return out;
  const double dir = t1 > t0 ? 1 : -1, span = std::fabs(t1 - t0), root_n = std::sqrt(static_cast<double>(n));
  constexpr double eps = std::numeric_limits<double>::epsilon();
  const double newton_tolerance = std::max(10 * eps / o.relative, std::min(0.03, std::sqrt(o.relative)));
  auto absolute = [&](std::size_t i) { return o.absolutes.empty() ? o.absolute : o.absolutes[i]; };
  auto call = [&](double t, const std::vector<double>& y, std::vector<double>& d) { out.evaluations++; f(t, y, d); };

  std::vector<double> f0(n), scale(n), work(n), error(n), f1(n);
  call(t0, out.y, f0);
  auto set_scale = [&] { for (std::size_t i = 0; i < n; i++) scale[i] = absolute(i) + o.relative * std::fabs(out.y[i]); };
  set_scale();
  auto norm = [&](const std::vector<double>& v) {
    double s = 0;
    for (std::size_t i = 0; i < n; i++) { const double q = v[i] / scale[i]; s += q * q; }
    return std::sqrt(s) / root_n;
  };
  calx::linalg::Matrix J(n);
  auto take_jacobian = [&](double t, const std::vector<double>& y, const std::vector<double>& fy) {
    out.jacobians++;
    if (jacobian) { std::fill(J.a.begin(), J.a.end(), 0.0); jacobian(t, y, J); return; }
    std::vector<double> yy(y), g(n);
    for (std::size_t j = 0; j < n; j++) {
      const double d = std::copysign(std::sqrt(eps) * std::max(std::fabs(y[j]), absolute(j) / o.relative * 1e-2), fy[j] == 0 ? 1 : fy[j]);
      yy[j] = y[j] + d;
      const double taken = yy[j] - y[j];
      call(t, yy, g);
      for (std::size_t i = 0; i < n; i++) J(i, j) = (g[i] - fy[i]) / taken;
      yy[j] = y[j];
    }
  };
  take_jacobian(t0, out.y, f0);

  double h = o.first_step;
  if (!(h > 0)) {  // Hairer, Nørsett and Wanner, §II.4, for the estimate's order 3
    const double d0 = norm(out.y), d1 = norm(f0);
    const double h0 = d0 < 1e-5 || d1 < 1e-5 ? 1e-6 * span : std::min(0.01 * d0 / d1, span);
    for (std::size_t i = 0; i < n; i++) work[i] = out.y[i] + dir * h0 * f0[i];
    call(t0 + dir * h0, work, f1);
    for (std::size_t i = 0; i < n; i++) work[i] = f1[i] - f0[i];
    const double d2 = norm(work) / h0, m = std::max(d1, d2);
    h = std::min(100 * h0, m <= 1e-15 ? std::max(1e-6 * span, 1e-3 * h0) : std::pow(0.01 / m, 0.25));
  }
  h = std::min({h, o.maximum_step, span});

  Factor<double> real;
  Factor<std::complex<double>> pair;
  bool factored = false, current = true, have_old = false;
  double h_old = 0, error_old = 0;
  std::array<std::vector<double>, 3> Z, W, F;
  for (auto* a : {&Z, &W, &F})
    for (auto& v : *a) v.assign(n, 0.0);
  std::vector<double> dw(n);
  std::vector<std::complex<double>> dc(n);
  RadauStep step, last;

  for (std::size_t count = 0; count < o.maximum_steps; count++) {
    bool accepted = false, rejected = false;
    while (!accepted) {
      const double left = std::fabs(t1 - out.t);
      bool final_step = false;
      if (h >= left * (1 - 1e-14)) { h = left; final_step = true; if (h != h_old) factored = false; }
      if (!final_step && h < 16 * eps * std::fabs(out.t)) throw std::runtime_error("calx::integrators::radau: the step fell below rounding");
      const double hs = dir * h;
      // The stages begun from the last step's polynomial, carried forward.
      if (have_old) {
        for (int s = 0; s < 3; s++) {
          const double u = (out.t + c[s] * hs - last.t0) / (last.t1 - last.t0);
          for (std::size_t i = 0; i < n; i++) Z[s][i] = last.y0[i] + u * (last.q[0][i] + u * (last.q[1][i] + u * last.q[2][i])) - out.y[i];
        }
      } else {
        for (auto& z : Z) std::fill(z.begin(), z.end(), 0.0);
      }
      bool converged = false;
      int iterations = 0;
      double rate = 0;
      for (;;) {
        if (!factored) {
          out.factorisations++;
          if (!real.build(J, mu / hs) || !pair.build(J, mu_c / hs)) break;
          factored = true;
        }
        for (int s = 0; s < 3; s++)
          for (std::size_t i = 0; i < n; i++) W[s][i] = TI[s][0] * Z[0][i] + TI[s][1] * Z[1][i] + TI[s][2] * Z[2][i];
        double before = 0;
        rate = 0;
        converged = false;
        bool finite = true;
        auto Z0 = Z;
        for (iterations = 1; iterations <= 6; iterations++) {
          for (int s = 0; s < 3 && finite; s++) {
            for (std::size_t i = 0; i < n; i++) work[i] = out.y[i] + Z[s][i];
            call(out.t + c[s] * hs, work, F[s]);
            for (double v : F[s])
              if (!std::isfinite(v)) { finite = false; break; }
          }
          if (!finite) break;
          const std::complex<double> m = mu_c / hs;
          for (std::size_t i = 0; i < n; i++) {
            dw[i] = TI[0][0] * F[0][i] + TI[0][1] * F[1][i] + TI[0][2] * F[2][i] - mu / hs * W[0][i];
            const std::complex<double> g{TI[1][0] * F[0][i] + TI[1][1] * F[1][i] + TI[1][2] * F[2][i], TI[2][0] * F[0][i] + TI[2][1] * F[1][i] + TI[2][2] * F[2][i]};
            dc[i] = g - m * std::complex<double>{W[1][i], W[2][i]};
          }
          real.solve(dw);
          pair.solve(dc);
          double size = 0;
          for (std::size_t i = 0; i < n; i++) size += (dw[i] * dw[i] + std::norm(dc[i])) / (scale[i] * scale[i]);
          size = std::sqrt(size / (3 * static_cast<double>(n)));
          if (iterations > 1) rate = size / before;
          if (iterations > 1 && (rate >= 1 || std::pow(rate, 6 - iterations) / (1 - rate) * size > newton_tolerance)) break;
          for (std::size_t i = 0; i < n; i++) {
            W[0][i] += dw[i];
            W[1][i] += dc[i].real();
            W[2][i] += dc[i].imag();
            for (int s = 0; s < 3; s++) Z[s][i] = T[s][0] * W[0][i] + T[s][1] * W[1][i] + T[s][2] * W[2][i];
          }
          if (size == 0 || (iterations > 1 && rate / (1 - rate) * size < newton_tolerance) || (iterations == 1 && size < 1e-3 * newton_tolerance)) { converged = true; break; }
          before = size;
        }
        if (converged || current) break;
        take_jacobian(out.t, out.y, f0);  // an old Jacobian is the first thing to blame
        current = true;
        factored = false;
        Z = Z0;
      }
      if (!converged) {
        h *= 0.5;
        factored = false;
        have_old = false;
        out.rejected++;
        continue;
      }
      // The error, (μ/h − J)⁻¹ (f₀ + Σ e_i Z_i / h), filtered once more on the first step and after a rejection.
      for (std::size_t i = 0; i < n; i++) {
        work[i] = (e[0] * Z[0][i] + e[1] * Z[1][i] + e[2] * Z[2][i]) / hs;
        error[i] = f0[i] + work[i];
      }
      real.solve(error);
      step.y1 = out.y;
      for (std::size_t i = 0; i < n; i++) step.y1[i] += Z[2][i];
      const std::vector<double> scale_before = scale;
      for (std::size_t i = 0; i < n; i++) scale[i] = absolute(i) + o.relative * std::max(std::fabs(out.y[i]), std::fabs(step.y1[i]));
      double size = norm(error);
      const double safety = 0.9 * (2 * 6 + 1) / (2 * 6 + iterations);
      if (size > 1 && (rejected || !have_old)) {
        for (std::size_t i = 0; i < n; i++) error[i] += out.y[i];
        call(out.t, error, f1);
        for (std::size_t i = 0; i < n; i++) error[i] = f1[i] + work[i];
        real.solve(error);
        size = norm(error);
      }
      auto factor = [&] {
        const double p = size == 0 ? 10.0 : std::pow(size, -0.25);
        const double predictive = have_old && error_old > 0 && size > 0 ? h / h_old * std::pow(error_old / size, 0.25) : 1.0;
        return std::min(1.0, predictive) * p;
      };
      if (!(size <= 1)) {
        out.rejected++;
        rejected = true;
        h *= std::isfinite(size) ? std::max(0.2, safety * factor()) : 0.2;
        factored = false;
        scale = scale_before;
        continue;
      }
      accepted = true;
      out.accepted++;
      const bool refresh = iterations > 2 && rate > 1e-3;
      double grow = std::min(10.0, safety * factor());
      if (!refresh && grow < 1.2) grow = 1; else factored = false;
      step.t0 = out.t;
      step.t1 = final_step ? t1 : out.t + hs;
      step.y0 = out.y;
      for (int k = 0; k < 3; k++) {
        step.q[k].resize(n);
        for (std::size_t i = 0; i < n; i++) step.q[k][i] = Z[0][i] * P[0][k] + Z[1][i] * P[1][k] + Z[2][i] * P[2][k];
      }
      out.t = step.t1;
      out.y = step.y1;
      h_old = h;
      error_old = std::max(size, 1e-10);
      have_old = true;
      last = step;
      call(out.t, out.y, f0);
      set_scale();
      if (!observe(std::as_const(step))) { out.stopped = true; return out; }
      if (final_step) return out;
      if (refresh) { take_jacobian(out.t, out.y, f0); current = true; } else current = false;
      const double next = std::min(h * grow, o.maximum_step);
      if (next != h) factored = false;
      h = next;
    }
  }
  throw std::runtime_error("calx::integrators::radau: too many steps");
}
inline RadauResult radau(const StiffField& f, const StiffJacobian& jacobian, double t0, std::vector<double> y0, double t1, const RadauOptions& o = {}) {
  return radau(f, jacobian, t0, std::move(y0), t1, o, [](const RadauStep&) { return true; });
}

}  // namespace calx::integrators
