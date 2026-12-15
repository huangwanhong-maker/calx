# 0023. Reduced Precision Emulated, with Stochastic Rounding

- **Status:** Proposed, awaiting the user's review (2026-12-13).
- **Date:** 2026-12-13
- **Decided by:** the infrastructure's platform for climate computation (its idea record `development/ideas/2026-12-12-emerging-computing-for-the-climate.md`, Phase 2), at the user's word to begin its Phases 1 to 3. The platform judges substrates standing in for a part of a climate model against a digital baseline. One baseline is the same part computed at half precision, and one candidate is the fast scale of Lorenz's two-scale system run at reduced precision, which the literature found both costly and tolerant of error (Düben et al. 2014).

## 1. Context

calx computed in double and float only. The question of what a computation becomes at 16 bits, or at a declared width, could not be asked without hardware for each format. rpe (Dawson and Düben 2017) emulates reduced precision in Fortran by rounding each result held in a double. Paxton et al. (2022) add stochastic rounding and show that it keeps a climate model's statistics where rounding to nearest loses them.

## 2. Decision

`numerics/number_systems`, a module the numerics README had planned for IEEE formats, begins with `formats.hpp`:

- a format is its precision and its range of exponents, with subnormals kept or flushed; binary16, bfloat16, binary32 and binary64 are given, others declared;
- `round` rounds a double to the format, to nearest with ties to even, toward zero, or stochastically with the uniform from a `calx::random::Stream` the caller gives;
- rounding to nearest is computed from the exact fraction of the quantum, so the floating-point environment's mode plays no part;
- `Rounder` holds a format, a mode and a stream, and counts what it rounds, so that the operations a computation does at reduced precision are counted from its code;
- `Format::exact_operations` says whether +, −, ×, ÷ and √ computed in double and rounded are correctly rounded in the format (2p + 2 ≤ 53; Figueroa 1995).

## 3. Alternatives Considered

- **Bit manipulation of IEEE patterns.** Faster, and tied to formats that are IEEE interchange formats; a declared format of any width would need its own code.
- **A number type with overloaded operators,** as rpe's. It hides where a rounding happens, and every expression would round at every operator, including those the target hardware would fuse. Left open (the module's README).
- **Hardware half precision** (`_Float16`). Not on every compiler and machine here, and bfloat16 and declared widths would still need emulation.
- **Stochastic rounding with a hidden generator.** It would break reproducibility across threads; the stream is the caller's, keyed by what it is for.

## 4. Consequences

`check_calx_formats` (35 checks): binary16 exhaustively, every finite value fixed and every midpoint rounded to the even neighbour; binary32 equal to the machine's conversion on a million doubles; Figueroa's theorem on 200,000 pairs; stochastic rounding unbiased, with the right probability, deterministic by key; a sum of 10,000 terms of 10⁻⁴ stagnating at 0.25 in binary16 rounded to nearest and reaching 1.001 rounded stochastically. calx's invariant 4 holds: precision is reduced only by a format named at the call.
