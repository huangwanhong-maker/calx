# 0022. Partitioning Hypergraphs and Placing Their Parts

- **Status:** Accepted, provisionally (2026-12-06).
- **Date:** 2026-12-06
- **Decided by:** Claude, for the infrastructure's neuromorphic machines (its design, Phase 1), at the user's word to proceed as designed.

## 1. Context

Deploying a spiking network onto a machine of cores divides its neurons among cores within each core's capacities (neurons, synapses, memory), so that as little traffic as possible crosses between cores, and then places the parts on the cores of a mesh so that heavy traffic travels few hops. The first is capacitated hypergraph partitioning: a neuron's spike is multicast to its targets, sent once to each other core, so the right cost is the connectivity Σ_e w_e (λ_e − 1) of a net from the neuron to its targets, not the edges cut. The second is the quadratic assignment problem. Both are general: a simulation's logical processes are divided among threads by the first (decision 0021), and a facility's departments are laid out by the second. calx held the linear assignment problem and the knapsack, nothing for either.

## 2. Decision

In `numerics/optimisation`:

- `partition.hpp`: hypergraphs with vertex weights in several dimensions and weighted nets; `partition(h, k, capacity, options)`, multilevel (heavy-edge matching within a quarter of the least capacity, identical nets merged; greedy region growing on the coarsest; k-way Fiduccia–Mattheyses refinement by the connectivity gain at every level, negative moves taken and rolled back to the best prefix), capacities hard, the best of several independent cycles, deterministic by seed; `partition_exact` by branch and bound for up to 24 vertices; `connectivity`.
- `qap.hpp`: `qap_cost`; the Gilmore–Lawler bound on the Hungarian method; `qap_exact` by branch and bound for up to 12 facilities; `qap_local` by exchanges and moves with Taillard's O(n) changes of cost; `place`, a greedy construction, local search and iterated local search, exact for small problems or when the cost meets the bound.

## 3. Alternatives Considered

- **KaHyPar, METIS or PaToH behind the interface.** Far stronger on large instances; KaHyPar is GPL-3 and METIS Apache-2.0 (now), PaToH's licence is not open. The interface here is small enough that a backend can be put behind it when sizes demand, as invariant 6 allows; the method itself is how the problem is learnt and checked.
- **Edge cut instead of connectivity.** Simpler, and wrong for multicast: a neuron with ten targets on one other core would count ten times.
- **Spectral or recursive bisection.** Recursive bisection fixes early cuts that k-way refinement can undo; spectral methods ignore capacities in several dimensions.
- **Robust tabu search for the QAP (Taillard 1991).** Stronger on hard instances; iterated local search is enough for the sizes of a first machine, and the bound says how far a placement may be from the best.

## 4. Consequences

`check_calx_partition` (16 checks): brute force on 300 random hypergraphs, the heuristic feasible wherever a map exists and optimal on 298 of them; a planted partition's cut met; a 32 × 32 grid's best cut 64 from ten seeds with the mean 11% above it; two dimensions and unequal parts kept; infeasibility reported. `check_calx_qap` (11 checks): brute force on 300 random problems, the bound never above the optimum, iterated local search reaching it on all; a ring on a mesh at its optimum 32; a star where the bound is tight and proves the placement optimal. A one-vertex move cannot rebalance a partition with no slack; swaps are open.

Refinement was first written to recompute a moved vertex's neighbours' gains toward every candidate part, net by net. On a dense hypergraph that does not finish: a random spiking network of 1,250 neurons has nets of about 126 pins and each vertex in about 126 nets, and one pass cost on the order of 10¹² operations, so a partition into 16 parts did not finish in ten minutes. Refinement now caches, within a pass, each vertex's base(v) = Σ_{e ∋ v} w_e [Φ(e, part v) = 1], its total W(v), and present(v, q) = Σ_{e ∋ v} w_e [Φ(e, q) > 0] for the parts its nets touch, so that g(v, q) = base(v) − (W(v) − present(v, q)). A move updates the cache exactly through its critical nets only. When Φ(e, to) becomes 1 or Φ(e, from) becomes 0, present changes for every pin. When Φ(e, to) becomes 2 or Φ(e, from) becomes 1, base changes for the one pin concerned (Sanchis 1989). No other net changes a gain. The greedy start credits a part once per net by a stamp, instead of scanning the earlier pins.

The partition into 16 parts now takes under two seconds. One cycle into 64 parts of a network of 2,500 neurons, with nets of about 250 pins, fell from 83 s to 2.9 s and reached the same partition. Building each pass's cache through a dense scratch of the k parts, instead of searching a vertex's short list of touched parts net by net, brought it to 1.4 s. A whole partition with the default options now takes 24 s packed into 20 cores, and 4.7 s a cycle spread under tight capacities. `check_calx_partition_cache` compiles the partitioner with `CALX_PARTITION_VERIFY_CACHE`, which compares every vertex's cached best move with a scan of Φ after every move. On 80 random hypergraphs it found no disagreement in about 180,000 moves.
