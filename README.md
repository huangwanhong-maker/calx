# calx

*A retargetable numerical computing library.* The name comes from *calx*, the Latin word for the small stone once used for counting, from which "calculus" derives.

## 1. Purpose

calx lets a numerical computation be written once and run on the CPU today, and on other devices later, including devices that do not yet exist. It provides two things:

- **a computation stack.** It keeps six things separate: representation, schedule, compiler, runtime, task scheduler and device backends. The design follows TVM, Halide and MLIR.
- **general numerical methods**, built on that stack. These cover floating-point number systems, linear algebra, random numbers, approximation, special functions, transforms, signal processing, quadrature, integrators, solvers, optimisation, and the verification of results.

calx knows nothing about any scientific domain. It is one of the foundation libraries of [The Science Infrastructures](https://github.com/huangwanhong-maker/The-Science-Infrastructures), but it stands on its own.

## 2. Design Principles

- **Domain-agnostic.** calx works with numbers, arrays and devices, and knows nothing of physics, units or the Earth.
- **What is separate from how.**
  - A computation says *what* to compute.
  - A schedule says *how* the computation is mapped onto hardware.
  - A backend *realises* the result on a device.
- **New devices are additive.** Supporting a new device means adding one directory under `compute/backends/`. Nothing else changes.
- **Correctness before speed.** A simple CPU interpreter of the IR defines correct results, and every other backend is tested against it.
- **Declared precision.** Each computation declares the precision it needs, and calx never silently reduces it.
- **Own the interfaces, borrow the implementations.** LLVM, MLIR, TVM, Kokkos or SYCL implementations may be used inside backends, but never become part of calx's interfaces.

## 3. Organisation

| Path | Contents |
|---|---|
| [`compute/`](compute/) | The retargetable stack: `ir`, `schedule`, `compiler`, `runtime`, `scheduler`, `backends`; and `simulation`, systems simulated by their events |
| [`numerics/`](numerics/) | Number systems, linear algebra, random numbers, approximation, special functions, transforms, signal processing, quadrature, integrators, solvers, optimisation, verification |
| [`docs/`](docs/) | Architecture |
| [`development/`](development/) | Decisions and ideas |

## 4. Relation to Sibling Libraries

| Library | Scope | Relation to calx |
|---|---|---|
| [morphe](https://github.com/huangwanhong-maker/morphe) | Mathematical structures and their equivalences | Independent of calx |
| [physis](https://github.com/huangwanhong-maker/physis) | Geometry and theoretical physics | Depends on calx |

calx depends on no other library of the project.

## 5. Status

**Draft (2026-10-29).** The first modules are written in C++20 and checked, as the neuroscience domain's spiking networks need them ([decision 0004](development/decisions/0004-first-modules-and-the-build.md)): `random`, `linalg` (dense, the exponential, compressed rows), `integrators`, `special_functions` (erfcx), `differentiation` (jets of order 1 and 2, [decision 0005](development/decisions/0005-forward-differentiation.md)), `transforms` (the FFT of any length), `signal` (Welch's spectral density), `quadrature`, `solvers` (Brent), `verification`, and `compute/scheduler` (a pool of host threads). For the genome ([decision 0006](development/decisions/0006-lanes-task-graphs-and-the-genome.md)): the CPU backend's target description and vector lanes (`calx::cpu`), task graphs and dynamic loops in the scheduler, the symmetric eigenproblem and determinants, the gamma family of special functions, gamma, beta and binomial variates, and Brent's minimiser, the first content of `optimisation`. For the circulation of value ([decision 0007](development/decisions/0007-conjugate-gradients.md)): conjugate gradients on compressed sparse rows. For the foundations of inference and of the social sciences ([decision 0008](development/decisions/0008-optimisation-and-least-squares.md)): rectangular matrices, QR with column pivoting and least squares, Cholesky and band factorisations, the eigenvalues of general matrices, minima of several variables (Nelder–Mead, BFGS) and linear programmes (the simplex method). For the instruments of Cosmopoiesis ([decision 0009](development/decisions/0009-real-time-scheduling.md)): real-time scheduling, with tasks and their deadlines, the analyses of fixed priorities and EDF, constant bandwidth servers, elastic compression, a deterministic simulation and a dispatcher on the pool; and Schmidt's associated Legendre functions, moved from the geophysics domain. For the fields of Cosmopoiesis ([decision 0010](development/decisions/0010-kernel-awareness-and-extended-range-legendre.md)): the kernel's real-time classes, asked for and reported, and the Legendre functions in extended range. For the evolving fields of physis ([decision 0011](development/decisions/0011-the-theta-method.md)): the θ-method for large linear systems. For bodies and their motion ([decision 0012](development/decisions/0012-symplectic-integrators-and-small-systems.md)): Störmer–Verlet and RATTLE, and small dense systems. For mutational signatures ([decision 0014](development/decisions/0014-assignment-and-multinomial-variates.md)): the assignment problem and multinomial variates. For the analysis of images ([decision 0015](development/decisions/0015-the-symmetric-three-by-three-eigenproblem.md)): the symmetric 3 × 3 eigenproblem in closed form, one call per voxel. For structured populations ([decision 0016](development/decisions/0016-non-negative-matrices.md)): non-negative matrices, their Perron root and vectors, sensitivities and elasticities, the fundamental matrix and R₀. For the infrastructure's neuromorphic machines ([decision 0021](development/decisions/0021-discrete-event-simulation.md), [decision 0022](development/decisions/0022-partitioning-and-placement.md)): discrete-event simulation, sequential or in logical processes on threads with the same result (`compute/simulation`), and the partitioning of hypergraphs within capacities and the quadratic assignment problem (`optimisation`). The rest of the stack and of the numerics is designed and planned.

Build and check with CMake 3.20 or later:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## 6. License

calx is released under the MIT License. See [`LICENSE`](LICENSE).
