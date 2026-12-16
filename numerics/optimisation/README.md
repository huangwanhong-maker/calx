# optimisation: Minima and Linear Programmes

*Status: draft (2026-10-24): minima of a function of one variable on an interval ([decision 0006](../../development/decisions/0006-lanes-task-graphs-and-the-genome.md)); minima of several variables without and with derivatives, and linear programmes ([decision 0008](../../development/decisions/0008-optimisation-and-least-squares.md)); the assignment problem (2026-11-01, [decision 0014](../../development/decisions/0014-assignment-and-multinomial-variates.md)).* Trust regions, constrained nonlinear problems (SQP, interior point), quadratic and conic programming, nonlinear least squares (Levenberg–Marquardt) and stochastic methods are planned.

## 1. Concepts

A minimum without derivatives is found by narrowing an interval that holds it. Golden section narrows it by 0.618 at each evaluation, whatever the function; a parabola through the three best points jumps to the minimum of a smooth function. Brent's method takes the parabola's step where it is safe (inside the interval, and shorter than half the step before last) and golden section's otherwise, so it converges superlinearly near a smooth minimum and never more slowly than golden section. Near a minimum f is flat to second order, so x is known only to about √ε relative to its size.

In several variables, the Nelder–Mead method moves a simplex of n + 1 points by reflection, expansion, contraction and shrinking, using values only: robust on rough functions of a few variables, with no convergence theory beyond one dimension. With a gradient, a quasi-Newton method builds an approximation H of the inverse Hessian from the changes of the gradient along its steps (the BFGS update, which keeps H positive definite when the step satisfies the Wolfe conditions), and converges superlinearly. At the minimum of a negative log-likelihood, the inverse of the Hessian is the asymptotic covariance of the estimates; it is better computed afresh by differences than taken from BFGS's H, which knows the curvature only along the directions explored.

A linear programme minimises a linear function over a polyhedron; an optimum, if there is one, is at a vertex, and the simplex method walks from vertex to vertex (basis to basis) while the objective decreases. Phase I finds a first vertex or proves there is none; Bland's rule (least index entering and leaving) prevents the cycling that degenerate vertices can cause. The duals y, read from the final basis, price the constraints: ∂(optimal value)/∂b, zero on a slack constraint (complementary slackness) and with bᵀy equal to the optimal value (strong duality). The value of a zero-sum game is such a programme, and its two optimal mixed strategies are a primal and dual pair.

The assignment problem, the least-cost matching of n rows to distinct columns, is a linear programme whose vertices are all integral, so it can be solved as one; but its structure allows far better. The Hungarian method keeps dual potentials u, v with every reduced cost c_ij − u_i − v_j ≥ 0 and grows the matching one row at a time along the cheapest alternating path, a shortest-path search over the reduced costs, in O(n²m). When it ends, the matched reduced costs are 0 and the potentials prove the matching optimal.

## 2. Content

| Header | Content |
|---|---|
| `minimise.hpp` | `Minimum{x, f, iterations, evaluations, converged}`; `brent_minimise(f, a, b, tolerance)` (Brent 1973, ch. 5, localmin), `brent_maximise`; `golden_section(f, a, b, tolerance)` |
| `nelder_mead.hpp` | `nelder_mead(f, x0, NelderMeadOptions{x_tolerance, f_tolerance, max_evaluations, initial_step, adaptive})` → `NelderMeadResult{x, value, iterations, evaluations, converged}`: Lagarias, Reeds, Wright and Wright (1998); Gao and Han's (2012) adaptive coefficients; fminsearch's initial simplex and stopping test |
| `quasi_newton.hpp` | `bfgs(f, gradient, x0, BfgsOptions{gradient_tolerance, max_iterations, c1, c2, max_step})` and `bfgs(f, x0, options)` (central differences) → `BfgsResult{x, value, gradient_norm, iterations, evaluations, converged, inverse_hessian}`: Nocedal and Wright (2006), Algorithm 6.1 with the strong-Wolfe line search of Algorithms 3.5–3.6; `gradient_by_differences(f, x)`, `hessian_by_differences(f, x)` |
| `assignment.hpp` | `assignment(cost)` → `Assignment{column, cost, u, v}`: the least-cost injection of rows into columns (n ≤ m) by the Hungarian method in its O(n²m) shortest-augmenting-path form (Kuhn 1955; Munkres 1957; Burkard, Dell'Amico and Martello 2012, ch. 4), with the dual potentials as a certificate of optimality |
| `knapsack.hpp` | `knapsack(value, weight, capacity, node_limit)` → `Knapsack{chosen, value, weight, bound, exact, nodes}`: the subset of greatest total value within a capacity, by branch and bound in the order of the ratios with Dantzig's relaxation as the bound (Horowitz and Sahni 1974; Martello and Toth 1990, ch. 2); stopped at the node limit, the best found with the root's bound ([decision 0018](../../development/decisions/0018-the-knapsack.md)) |
| `submodular.hpp` | `greedy_submodular(n, f, k)` → `GreedySet{chosen, value, empty, bound, guarantee, evaluations}`: a monotone submodular set function maximised greedily with lazy evaluation (Minoux 1978), at least 1 − 1/e of the best k (Nemhauser, Wolsey and Fisher 1978), with the bound on the best computed from the instance, the least over the greedy sets of f(S) plus the k greatest gains; `greedy_submodular_budget(n, f, cost, budget)`, the better of greedy by gain and by gain per cost, at least (1 − 1/e)/2 of the best within the budget, its bound by a fractional knapsack of gains (Leskovec et al. 2007; decision 0019) |
| `partition.hpp` | `Hypergraph` (vertex weights in d dimensions, weighted nets; `add_net`, `add_edge`); `partition(h, k, capacity, PartitionOptions)` → `Partition{part, cost, cut, load, feasible, levels, exact}`: k parts within capacities in every dimension minimising the connectivity Σ_e w_e (λ_e − 1), multilevel with heavy-edge coarsening, greedy region growing and k-way Fiduccia–Mattheyses refinement at every level on gains cached and updated through critical nets only, the best of several cycles (Karypis and Kumar 1998; Çatalyürek and Aykanat 1999; Schlag et al. 2016); `partition_exact` by branch and bound (n ≤ 24); `connectivity(h, part)` ([decision 0022](../../development/decisions/0022-partitioning-and-placement.md)) |
| `qap.hpp` | `qap_cost(F, D, π)`; `gilmore_lawler(F, D)`, the lower bound by the Hungarian method (Gilmore 1962; Lawler 1963); `qap_exact` by branch and bound (n ≤ 12); `qap_local` by exchanges and moves to free locations with Taillard's (1991) O(n) changes; `place(F, D, PlaceOptions)` → `Placement{location, cost, bound, exact}`, greedy construction and iterated local search (decision 0022) |
| `conic.hpp` | `Cone`, `ConicProgram`, `solve_conic(program, ConicOptions)` → `ConicSolution`: second-order cone programs by Mehrotra's predictor–corrector method in Nesterov and Todd's scaling, with its residuals and gap as a certificate; an infeasible program reported as not converged ([decision 0024](../../development/decisions/0024-the-methods-beneath-astrodynamics.md), proposed) |
| `linear_programming.hpp` | `simplex(LinearProgram{c, a_ub, b_ub, a_eq, b_eq, lower, upper}, LpOptions)` → `LpResult{status, x, value, duals_ub, duals_eq, iterations}`: two-phase dense simplex with Bland's rule (Dantzig 1963; Bland 1977; Chvátal 1983); `LpStatus{optimal, infeasible, unbounded, iteration_limit}` |

Functions of several variables are called with a `std::span<const double>`; a gradient returns a `std::vector<double>`.

## 3. Checks

- `check_calx_optimisation`: minima known in closed form (a parabola, cos on [2, 4.5], x eˣ) to the method's guarantee; a parabola in a few evaluations, against golden section's many; a minimum at an end; a quartic, to what its flatness allows; a kink; a binomial log-likelihood's maximum; the refusal of an empty interval.
- `check_calx_nelder_mead` (14): Rosenbrock's function from (−1.2, 1) with the standard and the adaptive coefficients; a quadratic in three variables; x eˣ against Brent; Powell's singular function in four variables; the budget of evaluations; NaN as +∞; the caller's initial steps.
- `check_calx_quasi_newton` (17): Rosenbrock with its gradient (superlinear, to 10⁻⁹) and by differences; the extended Rosenbrock function in ten variables; a quadratic's minimiser, with H = A⁻¹ after n exact line searches (Nocedal and Wright §6.1); the normal log-likelihood's maximum and the covariance of (μ̂, σ̂²) from `hessian_by_differences` against σ²/n and 2σ⁴/n; gradients by differences against closed forms.
- `check_calx_assignment`: the least cost over every injection (brute force, 500 problems up to 6 × 8, real and tied integer costs); the dual certificate (u_i + v_j ≤ c_ij, equality on the assignment, v ≤ 0 off it, strong duality) up to 60 × 80; a hidden permutation recovered; refusals.
- `check_calx_knapsack` (14): every subset of 500 problems up to 14 items (real, and whole numbers with ties); dynamic programming's value on 60 problems of up to 60 items; the certificate on subset-sum problems, stopped early and allowed to finish; edges and refusals.
- `check_calx_partition` (16): brute force on 300 random hypergraphs (n ≤ 9, k ≤ 3, one or two dimensions), the branch and bound exact and the heuristic feasible wherever a map exists, never below the optimum, missing it on 2 of 300; a graph's cut; a planted partition of 8 clusters met; a 32 × 32 grid in four parts, the best cut 64 from ten seeds and the mean within a fifth of it; unequal parts in two dimensions kept; infeasibility reported; refusals.
- `check_calx_partition_cache` (2): compiled with `CALX_PARTITION_VERIFY_CACHE`, on 80 random hypergraphs every vertex's cached best move is a scan's after every move of every pass.
- `check_calx_qap` (11): brute force on 300 random problems (symmetric or not, some negative), the branch and bound exact, the Gilmore–Lawler bound never above the optimum, iterated local search reaching it on all; a ring of 16 on a 4 × 4 mesh at its optimum 32; a star whose bound is tight, the placement proved optimal; refusals.
- `check_calx_conic` (13): a linear programme against the simplex method; a projection onto a cone in closed form; the least norm under equalities, against QR; the geometric median; 40 random programs held to their certificate; an infeasible one, reported.
- `check_calx_submodular` (7): on 200 random weighted coverages and 100 facility locations, greedy at least 1 − 1/e of the best set listed, its bound never below it, lazy evaluation reaching what the plain rule reaches; under a budget on 150 instances, the set fits, at least (1 − 1/e)/2 of the best within the budget, its bound above it; lazy evaluation asking f under a third as often on 400 elements; refusals.
- `check_calx_linear_programming` (40): Chvátal's (1983) first example (13 at (2, 0, 1), duals (1, 0, 1)) and his cycling example (1 at (1, 0, 1, 0)); Hillier and Lieberman's Wyndor Glass problem (36 at (2, 6), shadow prices (0, 3/2, 1)) and radiation therapy (5.25 at (7.5, 4.5), with = and ≥ rows); an infeasible and an unbounded programme; bounds, a free variable and a redundant equality; complementary slackness, dual feasibility, reduced costs and strong duality at every optimum; rock–paper–scissors (value 0, uniform strategies for both players) and a 2 × 2 game (value 1/7 at (3/7, 4/7)).

## 4. Dependencies

`linalg` (the inverse Hessian is a `Matrix`; the constraint matrices are `Rectangular`).

## 5. References

- Bland, R. G. (1977), New finite pivoting rules for the simplex method, *Math. Oper. Res.* 2, 103–107.
- Burkard, R., Dell'Amico, M. and Martello, S. (2012), *Assignment Problems*, revised reprint, SIAM.
- Jonker, R. and Volgenant, A. (1987), A shortest augmenting path algorithm for dense and sparse linear assignment problems, *Computing* 38, 325–340.
- Kuhn, H. W. (1955), The Hungarian method for the assignment problem, *Naval Res. Logist. Q.* 2, 83–97.
- Munkres, J. (1957), Algorithms for the assignment and transportation problems, *J. SIAM* 5, 32–38.
- Brent, R. P. (1973), *Algorithms for Minimization without Derivatives*, Prentice-Hall, ch. 5.
- Chvátal, V. (1983), *Linear Programming*, Freeman.
- Dantzig, G. B. (1963), *Linear Programming and Extensions*, Princeton.
- Gao, F. and Han, L. (2012), Implementing the Nelder–Mead simplex algorithm with adaptive parameters, *Comput. Optim. Appl.* 51, 259–277.
- Hillier, F. S. and Lieberman, G. J., *Introduction to Operations Research*, McGraw-Hill (the Wyndor Glass and radiation-therapy examples, ch. 3–4 and 6).
- Kiefer, J. (1953), Sequential minimax search for a maximum, *Proc. AMS* 4, 502–506.
- Lagarias, J. C., Reeds, J. A., Wright, M. H. and Wright, P. E. (1998), Convergence properties of the Nelder–Mead simplex method in low dimensions, *SIAM J. Optim.* 9, 112–147.
- Moré, J. J., Garbow, B. S. and Hillstrom, K. E. (1981), Testing unconstrained optimization software, *ACM TOMS* 7, 17–41.
- Nelder, J. A. and Mead, R. (1965), A simplex method for function minimization, *Computer J.* 7, 308–313.
- Nocedal, J. and Wright, S. J. (2006), *Numerical Optimization*, 2nd ed., Springer.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T. and Flannery, B. P. (2007), *Numerical Recipes*, 3rd ed., Cambridge, §10.2–10.3.

## 6. Open Questions

1. Bounds and constraints for the minimisers (L-BFGS-B, or a transformation of variables), which likelihoods with positive parameters would use.
2. A revised or interior-point method for large sparse linear programmes.
