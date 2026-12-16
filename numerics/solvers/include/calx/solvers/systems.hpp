// Systems of nonlinear equations and nonlinear least squares, dense (decision 0024).
//
// newton_system solves F(x) = 0 for F: ℝⁿ → ℝᵐ by Newton's method with a backtracking line search on ‖F‖. The
// step is the least-squares solution of J d = −F where m ≥ n, and the one of least norm, Jᵀ(J Jᵀ)⁻¹(−F) by the
// QR factorisation of Jᵀ, where m < n: an underdetermined system (a target reached with variables to spare, as
// in the differential corrections of astrodynamics) is solved by moving its variables as little as possible
// (Nocedal and Wright 2006, Numerical Optimization, 2nd ed., §11.1; Golub and Van Loan 2013, §5.6).
//
// levenberg_marquardt minimises ½‖r(x)‖² (Marquardt 1963, J. Soc. Indust. Appl. Math. 11, 431): the step solves
// (JᵀJ + λ D) d = −Jᵀ r, D the diagonal of JᵀJ, as the least-squares problem of [J; √λ D^½], which squares no
// condition number; λ falls and rises by the gain ratio (Nielsen 1999, IMM-REP-1999-05).
//
// Jacobians are the caller's, or central differences (jacobian_by_differences). A failure is reported in
// `converged`, never thrown.
//
// Checks: tests/check_systems.cpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include <calx/linalg/qr.hpp>
#include <calx/linalg/rectangular.hpp>

namespace calx::solvers {

using calx::linalg::Rectangular;

struct SystemOptions {
  double residual = 1e-12;    // stop when the greatest |F_i| falls below this
  double step = 1e-14;        // or when the step falls below step · (1 + ‖x‖)
  int maximum_iterations = 100;
  int maximum_halvings = 30;  // of the line search
};

struct SystemSolution {
  std::vector<double> x, residual;
  double norm = 0;  // the greatest |F_i|
  int iterations = 0;
  bool converged = false;
};

namespace systems_detail {
inline double largest(std::span<const double> v) {
  double m = 0;
  for (double x : v) m = std::isfinite(x) ? std::max(m, std::fabs(x)) : INFINITY;
  return m;
}
inline double squares(std::span<const double> v) {
  double s = 0;
  for (double x : v) s += x * x;
  return s;
}
}  // namespace systems_detail

// The Jacobian of F at x by central differences, with steps δ max(|x_j|, scale_j).
template <class F>
inline Rectangular jacobian_by_differences(F&& f, const std::vector<double>& x, double delta = 6e-6, std::span<const double> scale = {}) {
  Rectangular J;
  for (std::size_t j = 0; j < x.size(); j++) {
    const double h = delta * std::max(std::fabs(x[j]), scale.empty() ? 1.0 : scale[j]);
    auto a = x, b = x;
    a[j] += h;
    b[j] -= h;
    const std::vector<double> fa = f(a), fb = f(b);
    if (j == 0) J = Rectangular(fa.size(), x.size());
    for (std::size_t i = 0; i < fa.size(); i++) J(i, j) = (fa[i] - fb[i]) / (a[j] - b[j]);
  }
  return J;
}

// The least-norm solution of J d = b where J has no more rows than columns, the least-squares one otherwise.
inline std::vector<double> least_norm(const Rectangular& J, std::span<const double> b) {
  if (J.rows >= J.cols) return calx::linalg::least_squares(J, b);
  const auto f = calx::linalg::qr(J.transpose());
  const std::size_t r = f.rank;  // Jᵀ P = Q R, so J d = b is Rᵀ (Qᵀ d) = Pᵀ b
  std::vector<double> pb(r);
  for (std::size_t i = 0; i < r; i++) pb[i] = b[f.permutation[i]];
  std::vector<double> z = calx::linalg::solve_upper_transpose(calx::linalg::r_factor(f, r), pb);
  z.resize(J.cols, 0.0);
  return calx::linalg::apply_q(f, z);
}

// F(x) = 0 from x0. f(x) gives F as a vector, jacobian(x) its Jacobian as a Rectangular.
template <class F, class J>
inline SystemSolution newton_system(F&& f, J&& jacobian, std::vector<double> x0, const SystemOptions& o = {}) {
  using namespace systems_detail;
  SystemSolution s;
  s.x = std::move(x0);
  s.residual = f(s.x);
  s.norm = largest(s.residual);
  for (; s.iterations < o.maximum_iterations; s.iterations++) {
    if (s.norm <= o.residual) { s.converged = true; return s; }
    std::vector<double> minus(s.residual.size());
    for (std::size_t i = 0; i < minus.size(); i++) minus[i] = -s.residual[i];
    const auto d = least_norm(jacobian(s.x), minus);
    const double phi = squares(s.residual);
    double t = 1;
    bool moved = false;
    for (int k = 0; k < o.maximum_halvings; k++, t *= 0.5) {
      std::vector<double> y = s.x;
      for (std::size_t i = 0; i < y.size(); i++) y[i] += t * d[i];
      std::vector<double> fy = f(y);
      if (std::isfinite(largest(fy)) && squares(fy) < (1 - 1e-4 * t) * phi) {
        s.x = std::move(y);
        s.residual = std::move(fy);
        s.norm = largest(s.residual);
        moved = true;
        break;
      }
    }
    if (!moved || t * std::sqrt(squares(d)) < o.step * (1 + std::sqrt(squares(s.x)))) { s.converged = s.norm <= o.residual; return s; }
  }
  s.converged = s.norm <= o.residual;
  return s;
}
template <class F>
inline SystemSolution newton_system(F&& f, std::vector<double> x0, const SystemOptions& o = {}) {
  return newton_system(f, [&](const std::vector<double>& x) { return jacobian_by_differences(f, x); }, std::move(x0), o);
}

struct LeastSquaresOptions {
  double gradient = 1e-12;  // stop when the greatest |(Jᵀr)_j| / √(JᵀJ)_jj falls below this · ‖r‖
  double step = 1e-13, reduction = 1e-15;
  double damping = 1e-3;
  int maximum_iterations = 200;
};

struct LeastSquaresSolution {
  std::vector<double> x, residual;
  double cost = 0;  // ½‖r‖²
  Rectangular jacobian;
  int iterations = 0;
  bool converged = false;
};

// ½‖r(x)‖² least, from x0.
template <class R, class J>
inline LeastSquaresSolution levenberg_marquardt(R&& r, J&& jacobian, std::vector<double> x0, const LeastSquaresOptions& o = {}) {
  using namespace systems_detail;
  LeastSquaresSolution s;
  s.x = std::move(x0);
  s.residual = r(s.x);
  s.cost = 0.5 * squares(s.residual);
  s.jacobian = jacobian(s.x);
  const std::size_t n = s.x.size();
  std::vector<double> D(n, 0.0);
  double lambda = o.damping, nu = 2;
  for (; s.iterations < o.maximum_iterations; s.iterations++) {
    const auto& A = s.jacobian;
    const std::size_t m = A.rows;
    const auto g = calx::linalg::multiply_transpose(A, s.residual);
    double steepest = 0;
    for (std::size_t j = 0; j < n; j++) {
      double c = 0;
      for (std::size_t i = 0; i < m; i++) c += A(i, j) * A(i, j);
      D[j] = std::max(D[j], c);
      if (c > 0) steepest = std::max(steepest, std::fabs(g[j]) / std::sqrt(c));
    }
    if (steepest <= o.gradient * std::sqrt(2 * s.cost) || s.cost == 0) { s.converged = true; return s; }
    Rectangular K(m + n, n);
    std::copy(A.a.begin(), A.a.end(), K.a.begin());
    std::vector<double> b(m + n, 0.0);
    for (std::size_t i = 0; i < m; i++) b[i] = -s.residual[i];
    bool accepted = false;
    for (int inner = 0; inner < 60; inner++) {
      for (std::size_t j = 0; j < n; j++) K(m + j, j) = std::sqrt(lambda * (D[j] > 0 ? D[j] : 1.0));
      const auto d = calx::linalg::least_squares(K, b);
      std::vector<double> y = s.x;
      double predicted = 0;
      for (std::size_t j = 0; j < n; j++) {
        y[j] += d[j];
        predicted += 0.5 * d[j] * (lambda * D[j] * d[j] - g[j]);
      }
      const bool small = std::sqrt(squares(d)) <= o.step * (1 + std::sqrt(squares(s.x)));
      auto ry = r(y);
      const double cost = std::isfinite(largest(ry)) ? 0.5 * squares(ry) : INFINITY;
      if (cost < s.cost) {
        const double rho = predicted > 0 ? (s.cost - cost) / predicted : 1, fall = s.cost - cost;
        const double q = 2 * rho - 1;
        lambda *= std::max(1.0 / 3, 1 - q * q * q);
        nu = 2;
        const bool flat = fall <= o.reduction * s.cost;
        s.x = std::move(y);
        s.residual = std::move(ry);
        s.cost = cost;
        s.jacobian = jacobian(s.x);
        if (small || flat) { s.converged = true; s.iterations++; return s; }
        accepted = true;
        break;
      }
      if (small) { s.converged = true; return s; }  // no shorter step lowers the cost: rounding reached
      lambda *= nu;
      nu *= 2;
    }
    if (!accepted) return s;
  }
  return s;
}
template <class R>
inline LeastSquaresSolution levenberg_marquardt(R&& r, std::vector<double> x0, const LeastSquaresOptions& o = {}) {
  return levenberg_marquardt(r, [&](const std::vector<double>& x) { return jacobian_by_differences(r, x); }, std::move(x0), o);
}

}  // namespace calx::solvers
