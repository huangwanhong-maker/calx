// Second-order cone programs, dense (decision 0024):
//
//   minimise cᵀx subject to A x = b, G x + s = h, s ∈ K = ℝ₊^l × Q^{q₁} × … × Q^{q_k},
//
// Q^q = {(u, v) ∈ ℝ × ℝ^{q−1} : ‖v‖ ≤ u}. Solved with its dual (maximise −bᵀy − hᵀz, Aᵀy + Gᵀz + c = 0, z ∈ K)
// by Mehrotra's predictor–corrector interior-point method in Nesterov and Todd's scaling (Nesterov and Todd
// 1997, Math. Oper. Res. 22, 1; Andersen, Dahl and Vandenberghe 2011, in Optimization for Machine Learning,
// ch. 3; the scaling of a second-order cone as in Domahidi, Chu and Boyd 2013, ECC, 3071). W is the scaling
// with W z = W⁻¹ s = λ; each iteration factorises the dense matrix [Gᵀ W⁻² G, Aᵀ; A, 0] once and solves with it
// twice, with iterative refinement.
//
// The certificate is the answer's own: primal and dual residuals and the gap sᵀz, all reported. The method
// starts infeasible and is not a homogeneous embedding: a program with no feasible point, or an unbounded one,
// is reported as not converged, without a proof of which it is.
//
// Checks: tests/check_conic.cpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <calx/linalg/dense.hpp>
#include <calx/linalg/rectangular.hpp>

namespace calx::optimisation {

struct ConicProgram {
  std::vector<double> c;
  linalg::Rectangular A;       // may have no rows
  std::vector<double> b;
  linalg::Rectangular G;
  std::vector<double> h;
  std::size_t nonnegative = 0;       // l: the first rows of G
  std::vector<std::size_t> cones;    // q₁, …, q_k, in the order of the rows that follow
};

struct ConicOptions {
  double tolerance = 1e-9;  // relative residuals and gap
  int maximum_iterations = 100;
};

struct ConicSolution {
  std::vector<double> x, y, z, s;
  double objective = 0, gap = 0, primal_residual = 0, dual_residual = 0;
  int iterations = 0;
  bool converged = false;
};

namespace conic_detail {
using V = std::vector<double>;
inline double dot(const V& a, const V& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.size(); i++) s += a[i] * b[i];
  return s;
}
inline double norm(const V& a) { return std::sqrt(dot(a, a)); }

struct Cone {
  std::size_t l = 0;
  std::vector<std::size_t> q;
  template <class F>
  void blocks(F&& f) const {  // f(offset, size) for every second-order cone
    std::size_t at = l;
    for (std::size_t n : q) { f(at, n); at += n; }
  }
  double degree() const { return static_cast<double>(l + q.size()); }
  V identity(std::size_t m) const {
    V e(m, 0.0);
    for (std::size_t i = 0; i < l; i++) e[i] = 1;
    blocks([&](std::size_t o, std::size_t) { e[o] = 1; });
    return e;
  }
  // u ∘ v.
  V product(const V& u, const V& v) const {
    V w(u.size());
    for (std::size_t i = 0; i < l; i++) w[i] = u[i] * v[i];
    blocks([&](std::size_t o, std::size_t n) {
      w[o] = 0;
      for (std::size_t i = 0; i < n; i++) w[o] += u[o + i] * v[o + i];
      for (std::size_t i = 1; i < n; i++) w[o + i] = u[o] * v[o + i] + v[o] * u[o + i];
    });
    return w;
  }
  // x with λ ∘ x = d.
  V divide(const V& lambda, const V& d) const {
    V x(d.size());
    for (std::size_t i = 0; i < l; i++) x[i] = d[i] / lambda[i];
    blocks([&](std::size_t o, std::size_t n) {
      double ll = 0, ld = 0;
      for (std::size_t i = 1; i < n; i++) { ll += lambda[o + i] * lambda[o + i]; ld += lambda[o + i] * d[o + i]; }
      const double l0 = lambda[o], r = (l0 - std::sqrt(ll)) * (l0 + std::sqrt(ll));
      x[o] = (l0 * d[o] - ld) / r;
      for (std::size_t i = 1; i < n; i++) x[o + i] = (d[o + i] - x[o] * lambda[o + i]) / l0;
    });
    return x;
  }
  // The greatest α with u + α d in the cone, u within it.
  double step(const V& u, const V& d) const {
    double a = INFINITY;
    for (std::size_t i = 0; i < l; i++)
      if (d[i] < 0) a = std::min(a, -u[i] / d[i]);
    blocks([&](std::size_t o, std::size_t n) {
      double dd = d[o] * d[o], ud = u[o] * d[o], uu = 0;
      for (std::size_t i = 1; i < n; i++) { dd -= d[o + i] * d[o + i]; ud -= u[o + i] * d[o + i]; uu += u[o + i] * u[o + i]; }
      uu = (u[o] - std::sqrt(uu)) * (u[o] + std::sqrt(uu));
      const double disc = ud * ud - dd * uu;  // dd α² + 2 ud α + uu = 0
      if (disc >= 0) {
        const double w = -(ud + std::copysign(std::sqrt(disc), ud));
        for (double r : {dd != 0 ? w / dd : INFINITY, w != 0 ? uu / w : INFINITY})
          if (r > 0) a = std::min(a, r);
      }
      if (d[o] < 0) a = std::min(a, -u[o] / d[o]);
    });
    return a;
  }
  // How far v lies outside the cone (negative within it).
  double outside(const V& v) const {
    double w = -INFINITY;
    for (std::size_t i = 0; i < l; i++) w = std::max(w, -v[i]);
    blocks([&](std::size_t o, std::size_t n) {
      double vv = 0;
      for (std::size_t i = 1; i < n; i++) vv += v[o + i] * v[o + i];
      w = std::max(w, std::sqrt(vv) - v[o]);
    });
    return w;
  }
};

struct Scaling {
  const Cone& K;
  V d;                    // √(s/z) on the orthant
  std::vector<double> eta;
  V w;                    // w̄ of each cone, at its rows

  Scaling(const Cone& cone, const V& s, const V& z) : K(cone), d(cone.l), w(s.size(), 0.0) {
    for (std::size_t i = 0; i < K.l; i++) d[i] = std::sqrt(s[i] / z[i]);
    K.blocks([&](std::size_t o, std::size_t n) {
      auto hyper = [&](const V& u) {
        double t = 0;
        for (std::size_t i = 1; i < n; i++) t += u[o + i] * u[o + i];
        t = std::sqrt(t);
        return std::sqrt(std::max((u[o] - t) * (u[o] + t), 1e-300));
      };
      const double sj = hyper(s), zj = hyper(z);
      double sz = 0;
      for (std::size_t i = 0; i < n; i++) sz += s[o + i] * z[o + i];
      const double g = std::sqrt(0.5 * (1 + sz / (sj * zj)));
      for (std::size_t i = 0; i < n; i++) w[o + i] = (s[o + i] / sj + (i ? -1 : 1) * z[o + i] / zj) / (2 * g);
      eta.push_back(std::sqrt(sj / zj));
    });
  }
  // W u (or W⁻¹ u).
  V apply(const V& u, bool invert) const {
    V r(u.size());
    for (std::size_t i = 0; i < K.l; i++) r[i] = invert ? u[i] / d[i] : u[i] * d[i];
    std::size_t k = 0;
    K.blocks([&](std::size_t o, std::size_t n) {
      const double sign = invert ? -1 : 1, e = invert ? 1 / eta[k] : eta[k];
      k++;
      double wu = 0;
      for (std::size_t i = 1; i < n; i++) wu += sign * w[o + i] * u[o + i];
      r[o] = e * (w[o] * u[o] + wu);
      for (std::size_t i = 1; i < n; i++) r[o + i] = e * (u[o + i] + sign * w[o + i] * (u[o] + wu / (1 + w[o])));
    });
    return r;
  }
  // The rows of G scaled by W⁻¹, so that Gᵀ W⁻² G is their Gram matrix.
  linalg::Rectangular scale(const linalg::Rectangular& G) const {
    linalg::Rectangular R = G;
    const std::size_t c = G.cols;
    for (std::size_t i = 0; i < K.l; i++)
      for (std::size_t j = 0; j < c; j++) R(i, j) /= d[i];
    std::size_t k = 0;
    std::vector<double> wu(c);
    K.blocks([&](std::size_t o, std::size_t n) {
      const double e = 1 / eta[k++];
      std::fill(wu.begin(), wu.end(), 0.0);
      for (std::size_t i = 1; i < n; i++)
        for (std::size_t j = 0; j < c; j++) wu[j] -= w[o + i] * G(o + i, j);
      for (std::size_t i = 1; i < n; i++)
        for (std::size_t j = 0; j < c; j++) R(o + i, j) = e * (G(o + i, j) - w[o + i] * (G(o, j) + wu[j] / (1 + w[o])));
      for (std::size_t j = 0; j < c; j++) R(o, j) = e * (w[o] * G(o, j) + wu[j]);
    });
    return R;
  }
};

// LU with partial pivoting that keeps its row exchanges, to be solved with more than once.
struct PivotedLu {
  linalg::Matrix a;
  std::vector<std::size_t> row;
  explicit PivotedLu(linalg::Matrix M) : a(std::move(M)), row(a.n) {
    const std::size_t n = a.n;
    for (std::size_t i = 0; i < n; i++) row[i] = i;
    for (std::size_t c = 0; c < n; c++) {
      std::size_t p = c;
      for (std::size_t r = c + 1; r < n; r++)
        if (std::fabs(a(r, c)) > std::fabs(a(p, c))) p = r;
      if (p != c) {
        for (std::size_t j = 0; j < n; j++) std::swap(a(c, j), a(p, j));
        std::swap(row[c], row[p]);
      }
      const double piv = a(c, c);
      if (piv == 0) continue;
      for (std::size_t r = c + 1; r < n; r++) {
        const double q = a(r, c) / piv;
        a(r, c) = q;
        if (q == 0) continue;
        double* ar = &a.a[r * n];
        const double* ac = &a.a[c * n];
        for (std::size_t j = c + 1; j < n; j++) ar[j] -= q * ac[j];
      }
    }
  }
  V solve(const V& b) const {
    const std::size_t n = a.n;
    V x(n);
    for (std::size_t i = 0; i < n; i++) {
      x[i] = b[row[i]];
      for (std::size_t j = 0; j < i; j++) x[i] -= a(i, j) * x[j];
    }
    for (std::size_t i = n; i-- > 0;) {
      for (std::size_t j = i + 1; j < n; j++) x[i] -= a(i, j) * x[j];
      x[i] /= a(i, i);
    }
    return x;
  }
};
}  // namespace conic_detail

inline ConicSolution solve_conic(const ConicProgram& P, const ConicOptions& o = {}) {
  using namespace conic_detail;
  const std::size_t n = P.c.size(), p = P.A.rows, m = P.G.rows;
  Cone K{P.nonnegative, P.cones};
  std::size_t total = K.l;
  for (std::size_t q : K.q) { if (q == 0) throw std::invalid_argument("calx::optimisation::solve_conic: an empty cone"); total += q; }
  if (total != m || P.h.size() != m || P.b.size() != p || P.G.cols != n || (p && P.A.cols != n)) throw std::invalid_argument("calx::optimisation::solve_conic: sizes");

  // Solves [GᵀW⁻²G, Aᵀ, 0; A, 0, 0] for (dx, dy), with dz = W⁻²(G dx − rz).
  struct Kkt {
    const ConicProgram& P;
    linalg::Rectangular R;  // W⁻¹ G
    linalg::Matrix M;
    PivotedLu f{linalg::Matrix(0)};
    Kkt(const ConicProgram& pr, linalg::Rectangular scaled) : P(pr), R(std::move(scaled)) {
      const std::size_t nx = P.c.size(), np = P.A.rows;
      M = linalg::Matrix(nx + np);
      for (std::size_t r = 0; r < R.rows; r++)
        for (std::size_t i = 0; i < nx; i++) {
          const double v = R(r, i);
          if (v != 0)
            for (std::size_t j = 0; j <= i; j++) M(i, j) += v * R(r, j);
        }
      for (std::size_t i = 0; i < nx; i++)
        for (std::size_t j = 0; j < i; j++) M(j, i) = M(i, j);
      for (std::size_t r = 0; r < np; r++)
        for (std::size_t j = 0; j < nx; j++) M(nx + r, j) = M(j, nx + r) = P.A(r, j);
      linalg::Matrix reg = M;
      double t = 0;
      for (std::size_t i = 0; i < nx; i++) t = std::max(t, M(i, i));
      for (std::size_t i = 0; i < nx; i++) reg(i, i) += 1e-14 * t + 1e-300;
      for (std::size_t r = 0; r < np; r++) reg(nx + r, nx + r) -= 1e-14 / std::max(t, 1e-300);
      f = PivotedLu(std::move(reg));
    }
    V solve(const V& rhs) const {
      const std::size_t N = M.n;
      V x = f.solve(rhs);
      for (int k = 0; k < 2; k++) {
        V r = rhs;
        for (std::size_t i = 0; i < N; i++)
          for (std::size_t j = 0; j < N; j++) r[i] -= M(i, j) * x[j];
        const V d = f.solve(r);
        for (std::size_t i = 0; i < N; i++) x[i] += d[i];
      }
      return x;
    }
  };
  auto Gx = [&](const V& x) { return linalg::multiply(P.G, x); };
  auto Gt = [&](const V& z) { return linalg::multiply_transpose(P.G, z); };
  auto Ax = [&](const V& x) { return p ? linalg::multiply(P.A, x) : V{}; };
  auto At = [&](const V& y) { return p ? linalg::multiply_transpose(P.A, y) : V(n, 0.0); };

  ConicSolution sol;
  const V e = K.identity(m);
  // The start: the least ‖s‖ with the equalities kept, and the least ‖z‖ with the dual's; moved into the cone.
  {
    const Kkt k(P, P.G);
    V rhs(n + p);
    const V gh = Gt(P.h);
    for (std::size_t i = 0; i < n; i++) rhs[i] = gh[i];
    for (std::size_t i = 0; i < p; i++) rhs[n + i] = P.b[i];
    V u = k.solve(rhs);
    sol.x.assign(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(n));
    sol.s = Gx(sol.x);
    for (std::size_t i = 0; i < m; i++) sol.s[i] = P.h[i] - sol.s[i];
    for (std::size_t i = 0; i < n; i++) rhs[i] = -P.c[i];
    for (std::size_t i = 0; i < p; i++) rhs[n + i] = 0;
    u = k.solve(rhs);
    sol.z = Gx(V(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(n)));
    sol.y.assign(u.begin() + static_cast<std::ptrdiff_t>(n), u.end());
    for (V* v : {&sol.s, &sol.z}) {
      const double a = K.outside(*v);
      if (a >= -1e-8 * std::max(1.0, norm(*v)))
        for (std::size_t i = 0; i < m; i++) (*v)[i] += (1 + a) * e[i];
    }
  }
  const double nc = std::max(1.0, norm(P.c)), nb = std::max(1.0, std::max(norm(P.b), norm(P.h)));
  for (;; sol.iterations++) {
    V rx = At(sol.y), gz = Gt(sol.z), ry = Ax(sol.x), rz = Gx(sol.x);
    for (std::size_t i = 0; i < n; i++) rx[i] += gz[i] + P.c[i];
    for (std::size_t i = 0; i < p; i++) ry[i] -= P.b[i];
    for (std::size_t i = 0; i < m; i++) rz[i] += sol.s[i] - P.h[i];
    sol.gap = dot(sol.s, sol.z);
    sol.objective = dot(P.c, sol.x);
    sol.primal_residual = std::max(norm(ry), norm(rz)) / nb;
    sol.dual_residual = norm(rx) / nc;
    if (!std::isfinite(sol.gap + sol.objective)) return sol;
    if (sol.primal_residual <= o.tolerance && sol.dual_residual <= o.tolerance && sol.gap <= o.tolerance * std::max(1.0, std::fabs(sol.objective))) {
      sol.converged = true;
      return sol;
    }
    if (sol.iterations >= o.maximum_iterations) return sol;
    const Scaling W(K, sol.s, sol.z);
    const V lambda = W.apply(sol.z, false);
    const Kkt kkt(P, W.scale(P.G));
    // The Newton step with λ ∘ (W dz + W⁻¹ ds) = d, the residuals reduced by the factor f.
    auto direction = [&](const V& d, double f, V& dx, V& dy, V& dz, V& ds, V& wdz, V& wds) {
      const V q = K.divide(lambda, d);  // W dz + W⁻¹ ds
      const V wrz = W.apply(rz, true);
      V t(m);
      for (std::size_t i = 0; i < m; i++) t[i] = f * wrz[i] + q[i];
      const V g = linalg::multiply_transpose(kkt.R, t);
      V rhs(n + p);
      for (std::size_t i = 0; i < n; i++) rhs[i] = -f * rx[i] - g[i];
      for (std::size_t i = 0; i < p; i++) rhs[n + i] = -f * ry[i];
      const V u = kkt.solve(rhs);
      dx.assign(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(n));
      dy.assign(u.begin() + static_cast<std::ptrdiff_t>(n), u.end());
      wdz = linalg::multiply(kkt.R, dx);
      for (std::size_t i = 0; i < m; i++) wdz[i] += t[i];
      dz = W.apply(wdz, true);
      wds.resize(m);
      for (std::size_t i = 0; i < m; i++) wds[i] = q[i] - wdz[i];
      ds = W.apply(wds, false);
    };
    V dx, dy, dz, ds, wdz, wds;
    V d = K.product(lambda, lambda);
    for (double& v : d) v = -v;
    direction(d, 1, dx, dy, dz, ds, wdz, wds);
    const double a = std::min({1.0, K.step(sol.s, ds), K.step(sol.z, dz)});
    const double sigma = std::pow(1 - a, 3), mu = sol.gap / K.degree();
    const V cross = K.product(wds, wdz);
    for (std::size_t i = 0; i < m; i++) d[i] += sigma * mu * e[i] - cross[i];
    direction(d, 1 - sigma, dx, dy, dz, ds, wdz, wds);
    const double b = std::min(1.0, 0.99 * std::min(K.step(sol.s, ds), K.step(sol.z, dz)));
    for (std::size_t i = 0; i < n; i++) sol.x[i] += b * dx[i];
    for (std::size_t i = 0; i < p; i++) sol.y[i] += b * dy[i];
    for (std::size_t i = 0; i < m; i++) { sol.s[i] += b * ds[i]; sol.z[i] += b * dz[i]; }
  }
}

}  // namespace calx::optimisation
