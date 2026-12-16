// The algebraic Riccati and Lyapunov equations, dense (decision 0024).
//
// Continuous: AᵀP + PA − P G P + Q = 0 with G = B R⁻¹ Bᵀ. The stabilising solution spans the stable invariant
// subspace of the Hamiltonian H = [A, −G; −Q, −Aᵀ], whose projector is ½(I − sign H); sign H is Newton's
// iteration S ← ½(c S + (c S)⁻¹) scaled by c = |det S|^(−1/2n) (Roberts 1980, Int. J. Control 32, 677; Byers 1987,
// Linear Algebra Appl. 85, 267), and P solves the overdetermined system (sign H + I)[I; P] = 0.
//
// Discrete: P = AᵀPA − AᵀPB(R + BᵀPB)⁻¹BᵀPA + Q by the structure-preserving doubling algorithm (Chu, Fan, Lin and
// Wang 2004, Int. J. Control 77, 767), which converges quadratically to the stabilising solution.
//
// The Lyapunov equation AᵀP + PA + Q = 0 of a stable A is the continuous equation without its quadratic term.
// Checks: tests/check_riccati.cpp.

#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <calx/linalg/dense.hpp>
#include <calx/linalg/qr.hpp>
#include <calx/linalg/rectangular.hpp>

namespace calx::linalg {

// P of AᵀP + PA − PGP + Q = 0, with A − GP stable. G and Q symmetric.
inline Matrix riccati(const Matrix& A, const Matrix& G, const Matrix& Q) {
  const std::size_t n = A.n;
  if (G.n != n || Q.n != n) throw std::invalid_argument("calx::linalg::riccati: matrices of one order");
  Matrix S(2 * n);
  for (std::size_t i = 0; i < n; i++)
    for (std::size_t j = 0; j < n; j++) {
      S(i, j) = A(i, j);
      S(i, n + j) = -G(i, j);
      S(n + i, j) = -Q(i, j);
      S(n + i, n + j) = -A(j, i);
    }
  bool settled = false;
  for (int it = 0; it < 100 && !settled; it++) {
    const double c = std::exp(-log_determinant(S).log_abs / static_cast<double>(2 * n));
    const Matrix I = inverse(S);
    double change = 0, size = 0;
    const bool scale = it < 20;  // near the end the scaling is 1 and only adds rounding
    const double a = scale ? c : 1;
    for (std::size_t k = 0; k < S.a.size(); k++) {
      const double next = 0.5 * (a * S.a[k] + I.a[k] / a);
      change += std::fabs(next - S.a[k]);
      size += std::fabs(next);
      S.a[k] = next;
    }
    if (!std::isfinite(size)) throw std::runtime_error("calx::linalg::riccati: no stabilising solution (the Hamiltonian has eigenvalues on the imaginary axis)");
    settled = change <= 1e-13 * size;
  }
  if (!settled) throw std::runtime_error("calx::linalg::riccati: the sign iteration did not settle (eigenvalues on or near the imaginary axis)");
  Rectangular M(2 * n, n);  // [S12; S22 + I] P = −[S11 + I; S21]
  for (std::size_t i = 0; i < 2 * n; i++)
    for (std::size_t j = 0; j < n; j++) M(i, j) = S(i, n + j) + (i == n + j ? 1 : 0);
  const Qr f = qr(M);
  if (f.rank < n) throw std::runtime_error("calx::linalg::riccati: the stable subspace has no graph (not stabilisable)");
  Matrix P(n);
  for (std::size_t j = 0; j < n; j++) {
    std::vector<double> b(2 * n);
    for (std::size_t i = 0; i < 2 * n; i++) b[i] = -S(i, j) - (i == j ? 1 : 0);
    const auto p = least_squares(f, b);
    for (std::size_t i = 0; i < n; i++) P(i, j) = p[i];
  }
  for (std::size_t i = 0; i < n; i++)
    for (std::size_t j = 0; j < i; j++) P(i, j) = P(j, i) = 0.5 * (P(i, j) + P(j, i));
  return P;
}

// P of AᵀP + PA + Q = 0 for a stable A.
inline Matrix lyapunov(const Matrix& A, const Matrix& Q) { return riccati(A, Matrix(A.n), Q); }

// P of P = AᵀPA − AᵀPB(R + BᵀPB)⁻¹BᵀPA + Q with G = B R⁻¹ Bᵀ, that is P = Aᵀ P (I + G P)⁻¹ A + Q.
inline Matrix riccati_discrete(Matrix A, Matrix G, Matrix Q) {
  const std::size_t n = A.n;
  for (int it = 0; it < 60; it++) {
    const Matrix W = Matrix::identity(n) + G * Q;
    const Matrix WA = solve(W, A), WG = solve(W, G);
    const Matrix At = transpose(A);
    const Matrix dQ = At * Q * WA, dG = A * WG * At;
    A = A * WA;
    G = G + dG;
    Q = Q + dQ;
    const double change = norm1(dQ), size = norm1(Q);
    if (!std::isfinite(size)) break;
    if (change <= 1e-15 * size) {
      for (std::size_t i = 0; i < n; i++)
        for (std::size_t j = 0; j < i; j++) Q(i, j) = Q(j, i) = 0.5 * (Q(i, j) + Q(j, i));
      return Q;
    }
  }
  throw std::runtime_error("calx::linalg::riccati_discrete: no stabilising solution");
}

}  // namespace calx::linalg
