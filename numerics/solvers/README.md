# solvers: Roots and Nonlinear Systems

*Status: draft (2026-10-23): bracketed roots; systems of equations and least squares (2026-12-17, [decision 0024](../../development/decisions/0024-the-methods-beneath-astrodynamics.md), proposed).* Broyden's method, fixed points and continuation are planned; optimisation is a module of its own (`optimisation`).

## 1. Content

`roots.hpp`: `brent`, Brent's method for a root bracketed by a sign change, superlinear on smooth functions and never slower than bisection, to within 2 eps |x| + tolerance / 2.

`systems.hpp`: `newton_system`, Newton's method with a line search, its step the least-squares solution of an overdetermined system and the one of least norm of an underdetermined one (`least_norm`); `levenberg_marquardt` for nonlinear least squares; `jacobian_by_differences`. A failure is reported in `converged`, never thrown.

## 2. Checks

`check_systems.cpp` (14): a known root; a least-norm solution in one step; a start that only the line search holds; no root, reported; Rosenbrock's residuals; Meyer's problem against NIST's certified values. `check_solvers.cpp`: Roots known in closed form or to many digits, to the method's guarantee; a discontinuous sign change; the refusal of an unbracketed interval.

## 3. Dependencies

`linalg` (QR), for systems.

## 4. References

- Brent, R. P. (1973), *Algorithms for Minimization without Derivatives*, Prentice-Hall, ch. 4.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T. and Flannery, B. P. (2007), *Numerical Recipes*, 3rd ed., Cambridge, §9.3.
