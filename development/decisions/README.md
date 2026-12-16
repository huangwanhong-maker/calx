# Decision Log

Each record captures one decision that shapes the structure, interfaces or tooling of calx.

- Records are numbered and never rewritten.
- When a decision changes, write a new record that supersedes the old one, and point the old record's status to the new one.

## 1. Index

| No. | Decision | Status |
|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-scope-and-boundaries.md) | Scope and boundaries | Accepted |
| [0003](0003-retargetable-computation-stack.md) | Retargetable computation stack | Accepted |
| [0004](0004-first-modules-and-the-build.md) | The first modules and the build | Accepted, provisionally |
| [0005](0005-forward-differentiation.md) | Forward differentiation by truncated Taylor arithmetic | Accepted, provisionally |
| [0006](0006-lanes-task-graphs-and-the-genome.md) | Lanes, task graphs, and what the genome asks of calx | Accepted |
| [0007](0007-conjugate-gradients.md) | Conjugate gradients on compressed sparse rows | Accepted |
| [0008](0008-optimisation-and-least-squares.md) | Optimisation in several variables, linear programming, and the matrices of statistics | Accepted |
| [0009](0009-real-time-scheduling.md) | Real-time scheduling: tasks with deadlines, their analyses, servers, simulation and dispatch | Accepted, provisionally |
| [0010](0010-kernel-awareness-and-extended-range-legendre.md) | The kernel's real-time classes, asked; Legendre functions in extended range | Accepted, provisionally |
| [0011](0011-the-theta-method.md) | The θ-method for large linear systems | Accepted, provisionally |
| [0012](0012-symplectic-integrators-and-small-systems.md) | Symplectic integrators, free and constrained (Störmer–Verlet, RATTLE), and small dense systems | Accepted, provisionally |
| [0013](0013-multitaper-spectra-and-bispectra.md) | Slepian tapers, multitaper spectra, cross spectra and bispectra | Accepted, provisionally |
| [0014](0014-assignment-and-multinomial-variates.md) | The assignment problem and multinomial variates | Accepted, provisionally |
| [0015](0015-the-symmetric-three-by-three-eigenproblem.md) | The symmetric 3 × 3 eigenproblem in closed form | Accepted, provisionally |
| [0016](0016-non-negative-matrices.md) | Non-negative matrices: the Perron root, its sensitivities, and processes that leave their states | Accepted |
| [0017](0017-the-leading-walks-of-a-neumann-series.md) | The leading walks of a Neumann series: structural path analysis with an exact bound on what each branch holds | Accepted |
| [0018](0018-the-knapsack.md) | The 0/1 knapsack problem by branch and bound on Dantzig's relaxation, with a certificate when stopped early | Accepted |
| [0019](0019-greedy-submodular.md) | Greedy maximisation of a monotone submodular function, lazily, under a number or a budget, with a bound on the best computed from the instance | Accepted, provisionally |
| [0020](0020-band-lu.md) | General band matrices and their LU factorisation with partial pivoting, for nonsymmetric banded systems such as generators on a grid of cells | Accepted, provisionally |
| [0021](0021-discrete-event-simulation.md) | Discrete-event simulation: Parallel DEVS components on integer ticks with channels of positive latency, logical processes in conservative windows of the lookahead, the same run for every partition; coupled models as components | Accepted, provisionally |
| [0022](0022-partitioning-and-placement.md) | Capacitated k-way partitioning of hypergraphs by the connectivity metric, multilevel with k-way FM refinement, and the quadratic assignment problem with the Gilmore–Lawler bound and iterated local search | Accepted, provisionally |
| [0023](0023-reduced-precision-emulated.md) | Floating-point formats narrower than double emulated in `numerics/number_systems`, rounding to nearest, toward zero or stochastically from a caller's stream, with the operations counted | Proposed |
| [0024](0024-the-methods-beneath-astrodynamics.md) | The methods beneath astrodynamics: DOP853 with dense output and events, nonlinear systems with steps of least norm and least squares, Riccati's and Lyapunov's equations, second-order cone programs | Proposed |

## 2. Template

```markdown
# NNNN. Title

- **Status:** Proposed | Accepted | Superseded by NNNN
- **Date:** YYYY-MM-DD
- **Decided by:** …

## 1. Context
## 2. Decision
## 3. Alternatives Considered
## 4. Consequences
```
