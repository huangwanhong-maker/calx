// Checks of calx/linalg/riccati.hpp: the double integrator's closed form, continuous and discrete; random
// systems: the equation's residual, the symmetry and positivity of P, and the closed loop's stability; the
// Lyapunov equation against the integral it states; an unstabilisable system refused.

#include <calx/linalg/eigen.hpp>
#include <calx/linalg/eigenvalues.hpp>
#include <calx/linalg/riccati.hpp>
#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

using namespace calx::linalg;

int main() {
  calx::verification::Suite s;
  auto size = [](const Matrix& m) { return norm1(m); };
  {
    Matrix A(2), G(2);
    A(0, 1) = 1;
    G(1, 1) = 1;
    const Matrix P = riccati(A, G, Matrix::identity(2));  // P = [√3, 1; 1, √3]
    s.check("the double integrator: P = [√3, 1; 1, √3]", std::hypot(P(0, 0) - std::sqrt(3.0), P(0, 1) - 1, P(1, 1) - std::sqrt(3.0)), 1e-14);
  }
  {
    Matrix A(1), G(1), Q(1);
    A(0, 0) = 2; G(0, 0) = 1; Q(0, 0) = 1;  // p = 4p/(1 + p) + 1: p² − 4p − 1 = 0
    s.check("a scalar discrete equation: p = 2 + √5", riccati_discrete(A, G, Q)(0, 0) - 2 - std::sqrt(5.0), 1e-14);
  }
  calx::random::Stream g(20261217, 0, 0, 0);
  double residual = 0, discrete = 0, stable = -1e9, radius = 0, least = 1e9;
  for (int trial = 0; trial < 30; trial++) {
    const std::size_t n = 2 + trial % 6;
    Matrix A(n), B(n), C(n);
    for (auto& x : A.a) x = g.normal();
    for (auto& x : B.a) x = g.normal();
    for (auto& x : C.a) x = g.normal();
    const Matrix G = B * transpose(B), Q = C * transpose(C);
    const Matrix P = riccati(A, G, Q);
    const Matrix R = transpose(A) * P + P * A - P * G * P + Q;
    residual = std::max(residual, size(R) / (size(Q) + size(P) * size(A) * 2));
    for (const auto& z : eigenvalues(A - G * P)) stable = std::max(stable, z.real());
    least = std::min(least, symmetric_eigen(P).values.front());
    const Matrix D = riccati_discrete(A, G, Q);
    const Matrix L = solve(Matrix::identity(n) + G * D, A);  // the closed loop (I + GP)⁻¹ A
    discrete = std::max(discrete, size(transpose(A) * D * L + Q - D) / size(D));
    radius = std::max(radius, spectral_radius(L));
  }
  s.check("30 random continuous equations: the relative residual", residual, 1e-10);
  s.check("their closed loops are stable: the greatest real part, above 0", std::max(0.0, stable), 0);
  s.check("their solutions are positive: the least eigenvalue, below 0", std::min(0.0, least), 0);
  s.check("30 random discrete equations: the relative residual", discrete, 1e-11);
  s.require("their closed loops are stable: spectral radius below 1", radius < 1);
  {
    Matrix A(2);
    A(0, 0) = -1; A(0, 1) = 3; A(1, 1) = -2;  // ∫ e^{Aᵀt} e^{At} dt = [1/2, 1/2; 1/2, 1]
    const Matrix P = lyapunov(A, Matrix::identity(2));
    s.check("Lyapunov: ∫ exp(Aᵀt) exp(At) dt", std::hypot(P(0, 0) - 0.5, P(0, 1) - 0.5, P(1, 1) - 1), 1e-14);
  }
  {
    bool refused = false;
    try { Matrix A(1), Q(1); A(0, 0) = 0; riccati(A, Matrix(1), Q); } catch (const std::exception&) { refused = true; }
    s.require("eigenvalues on the imaginary axis are refused", refused);
  }
  return s.done();
}
