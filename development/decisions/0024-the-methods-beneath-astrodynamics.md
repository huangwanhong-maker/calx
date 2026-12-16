# 0024. The Methods Beneath Astrodynamics: DOP853, Systems of Equations, Riccati's Equations and Cone Programs

- **Status:** Proposed (2026-12-17).
- **Date:** 2026-12-17
- **Decided by:** the user asked for "all astrodynamics and related algorithms" (the infrastructure's ADR 0254, proposed). What names no orbit is numerical method, so Claude wrote it here first.

## 1. Context

Orbits are integrated for a long time at a precision near rounding, and are read at events (an apse, a crossing of a plane). Trajectories are found by solving systems of equations, often with more unknowns than equations. Feedback needs Riccati's equations, and a landing with the least propellant is a cone program. calx had Dormand and Prince's method of order 5, one equation in one unknown (Brent), linear programmes, and no Riccati solver.

## 2. Decision

- **`integrators/dop853.hpp`:** Dormand and Prince's method of order 8 with error estimates of orders 5 and 3, a continuous extension of order 7 evaluated only when asked for, and events located on it (`dop853`, `dop853_until`).
- **`solvers/systems.hpp`:** `newton_system`, with a line search, whose step is the least-squares solution of an overdetermined system and the one of least norm of an underdetermined one; `levenberg_marquardt`; `least_norm`; Jacobians by central differences. A failure is reported in `converged` and never thrown.
- **`linalg/riccati.hpp`:** the continuous algebraic Riccati equation by the matrix sign function, the discrete one by structure-preserving doubling, and Lyapunov's equation.
- **`optimisation/conic.hpp`:** second-order cone programs, dense, by Mehrotra's predictor–corrector method in Nesterov and Todd's scaling, with primal and dual residuals and the gap reported as its certificate.

## 3. Alternatives Considered

- **A symplectic or a multistep method as the main integrator.** Rejected here. The variational integrators are physis's, and a multistep method needs a start and a change of step that events interrupt.
- **Riccati's equations by a Schur decomposition.** Rejected: calx has no real Schur form of a nonsymmetric matrix, and the sign function needs only inverses.
- **A homogeneous embedding for cone programs,** which would prove a program infeasible. Deferred: the method as written says only that it did not converge.

## 4. Consequences

- **Checks, 49 in four programs:** `check_calx_dop853` (13), with Kepler's orbit carried a thousand radians and back and Arenstorf's closed after its period; `check_calx_systems` (14), with NIST's certified values of Meyer's problem; `check_calx_riccati` (9); `check_calx_conic` (13), with forty random programs held to their certificates.
- **Open:** sparse or banded Newton steps, which multiple shooting over hundreds of nodes would use; a homogeneous embedding; symplectic Runge–Kutta methods of high order.
