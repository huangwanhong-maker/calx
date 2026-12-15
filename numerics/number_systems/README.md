# number_systems: Floating-Point Formats and Their Emulation

*Status: draft (2026-12-13): formats narrower than double emulated with three roundings ([decision 0023](../../development/decisions/0023-reduced-precision-emulated.md)). Double-double, interval arithmetic and compensated summation as a module are planned.*

## 1. Purpose

A computation run at reduced precision (binary16, bfloat16, or a format of a declared number of bits) changes what it computes. Whether the change matters is a question about the computation, and is answered by running it at that precision. Hardware for every format is not at hand, so the format is emulated: each operation is done in double and its result rounded to the format, keeping the format's range, its subnormals or their flushing, and the rounding declared. For the basic operations rounded to nearest this is exact for formats of 25 bits or fewer (Figueroa 1995). Stochastic rounding is included because it keeps sums of small terms from stagnating, which is why it is studied for climate models (Paxton et al. 2022).

calx's invariant 4 says precision is never silently reduced. Here it is reduced on purpose, by a format named at every call.

## 2. Content

| Header | Content |
|---|---|
| `formats.hpp` | `Format{name, precision, emin, emax, subnormals}` with `largest`, `least_normal`, `least_subnormal`, `unit_roundoff`, `exact_operations`; `binary16()`, `bfloat16()`, `binary32()`, `binary64()`; `Rounding{nearest, toward_zero, stochastic}`; `round(x, format, mode)` and `round(x, format, stream)`; `Rounder(format, mode, stream)`, which rounds and counts |

## 3. Checks

`check_calx_formats` (35 checks): binary16 exhaustively (every finite value fixed, every midpoint to the even neighbour, the doubles beside it to the nearer, overflow at 65520); 1/3 in binary16 and bfloat16; binary32 against the machine's conversion on a million doubles; Figueroa's theorem on 200,000 pairs for +, −, ×, ÷ and √; rounding toward zero and flushing; stochastic rounding's two neighbours, its probability, its mean, its determinism by key; the stagnation of a sum in binary16 rounded to nearest (0.25 for 10,000 terms of 10⁻⁴) and its absence when rounded stochastically.

## 4. Dependencies

`calx::random`, for the stream of stochastic rounding.

## 5. References

- IEEE (2019), *IEEE Standard for Floating-Point Arithmetic*, IEEE Std 754-2019, §3.3 and §4.3.
- Figueroa del Cid, S. A. (1995), When is double rounding innocuous?, *ACM SIGNUM Newsletter* 30(3), 21–26.
- Dawson, A. and Düben, P. D. (2017), rpe v5: an emulator for reduced floating-point precision in large numerical simulations, *Geoscientific Model Development* 10, 2221–2230.
- Croci, M., Fasi, M., Higham, N. J., Mary, T. and Mikaitis, M. (2022), Stochastic rounding: implementation, error analysis and applications, *Royal Society Open Science* 9, 211631.
- Paxton, E. A., Chantry, M., Klöwer, M., Saffin, L. and Palmer, T. (2022), Climate modeling in low precision: effects of both deterministic and stochastic rounding, *Journal of Climate* 35, 1215–1229.

## 6. Open Questions

- Fused multiply-add, which rounds once, is not emulated.
- Whether a number type with overloaded operators (rpe's `rpe_var`) is worth its cost over an explicit `Rounder` at each operation.
- Posits and other non-IEEE formats.
