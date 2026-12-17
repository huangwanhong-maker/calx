# approximation: Functions Known at Points

*Status: draft (2026-12-17): cubic splines, monotone cubics and tables of two variables ([decision 0025](../../development/decisions/0025-the-methods-beneath-astrophysics.md), proposed).* Polynomial, Chebyshev and rational approximation are planned.

## 1. Content

`spline.hpp`:
- `Spline`: the cubic spline through given points, with not-a-knot, natural or clamped ends; its value, two derivatives, primitive and integral.
- `Monotone`: Steffen's piecewise cubic, with a continuous slope, monotone wherever the data are and with extrema only at nodes; `monotone_slopes`, its slopes.

`table.hpp`: `Table`, a function of two variables read from a rectangular grid by the product of two monotone cubics, with its two slopes; entries may be missing, and a cell that touches one is refused.

All of them refuse an argument outside their nodes: what lies beyond is the caller's to model.

## 2. Checks

`check_spline.cpp` (25 checks): cubics reproduced, with slope, curvature and integral; the order of convergence, 4 with not-a-knot and clamped ends and 2 with natural ones; SciPy's `CubicSpline` on uneven nodes; Steffen's cubic monotone and within the data where the spline overshoots; a table against a function and its slopes, with a missing entry.

## 3. Dependencies

None.

## 4. References

- de Boor, C. (2001), *A Practical Guide to Splines*, rev. ed., Springer.
- Steffen, M. (1990), A simple method for monotonic interpolation in one dimension, *Astron. Astrophys.* 239, 443–450.
