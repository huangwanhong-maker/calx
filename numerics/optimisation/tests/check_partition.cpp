// Checks of calx/optimisation/partition.hpp: capacitated k-way partitioning of hypergraphs by the connectivity metric.
//
// - Brute force: on 300 random hypergraphs of at most 9 vertices in 2 or 3 parts, partition_exact's cost equals the least over
//   every map within the capacities, and the multilevel heuristic is feasible, never below it, and equal to it on most.
// - The cost reported equals connectivity() of the map returned; a graph's edges as nets: the cost is the weight cut.
// - A planted partition: 8 clusters of 64 vertices, dense within and sparse between, with capacities that admit exactly the
//   clusters' weight and a little more: the cost found is at most the planted one.
// - A 32 × 32 grid into 4 parts of at most 264 (an imbalance of 3%), from ten seeds: the best cut is 64, two straight cuts, and
//   the mean within a fifth of it. (With
//   no slack at all no single move is feasible, and refinement by moves can do nothing: a limit of the method, which moves one
//   vertex at a time.)
// - Capacities in two dimensions are kept in every part; parts of different capacities.
// - Infeasible: a vertex heavier than any part is reported (feasible = false); refusals.

#include <calx/optimisation/partition.hpp>

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <cmath>
#include <string>
#include <vector>

using calx::optimisation::connectivity;
using calx::optimisation::Hypergraph;
using calx::optimisation::partition;
using calx::optimisation::partition_exact;

namespace {

bool within(const Hypergraph& h, const std::vector<std::uint32_t>& part, std::size_t k, const std::vector<double>& cap) {
  const std::size_t d = h.dimensions;
  std::vector<double> load(k * d, 0.0);
  for (std::size_t v = 0; v < h.vertices(); v++)
    for (std::size_t j = 0; j < d; j++) load[part[v] * d + j] += h.vertex_weight(v, j);
  for (std::size_t p = 0; p < k; p++)
    for (std::size_t j = 0; j < d; j++)
      if (load[p * d + j] > (cap.size() == d ? cap[j] : cap[p * d + j]) + 1e-9) return false;
  return true;
}

}  // namespace

int main() {
  calx::verification::Suite s;
  calx::random::Stream rng(20261206, 9, 0, 0);

  // ---- Brute force -----------------------------------------------------------------------------------------------------------------
  {
    int trials = 0, exact_ok = 0, heuristic_feasible = 0, heuristic_never_below = 0, heuristic_equal = 0, feasible_cases = 0, reported = 0;
    double worst_ratio = 1;
    for (int t = 0; t < 300; t++) {
      const std::size_t n = 3 + rng.below(7), k = 2 + rng.below(2), d = 1 + rng.below(2);
      Hypergraph h(n, d);
      for (std::size_t v = 0; v < n; v++) {
        std::vector<double> w(d);
        for (auto& x : w) x = static_cast<double>(1 + rng.below(3));
        h.set_weight(v, w);
      }
      const std::size_t nets = n + rng.below(2 * n);
      for (std::size_t e = 0; e < nets; e++) {
        std::vector<std::uint32_t> pins;
        const std::size_t size = 2 + rng.below(3);
        for (std::size_t i = 0; i < size; i++) pins.push_back(static_cast<std::uint32_t>(rng.below(n)));
        h.add_net(pins, static_cast<double>(1 + rng.below(4)));
      }
      std::vector<double> total(d, 0.0), cap(d);
      for (std::size_t v = 0; v < n; v++)
        for (std::size_t j = 0; j < d; j++) total[j] += h.vertex_weight(v, j);
      const double slack = 1.15 + 0.5 * rng.uniform();
      for (std::size_t j = 0; j < d; j++) cap[j] = std::ceil(total[j] / static_cast<double>(k) * slack) + 2;
      // brute force over k^n maps
      double best = std::numeric_limits<double>::infinity();
      std::vector<std::uint32_t> part(n, 0);
      std::size_t maps = 1;
      for (std::size_t i = 0; i < n; i++) maps *= k;
      for (std::size_t code = 0; code < maps; code++) {
        std::size_t c = code;
        for (std::size_t i = 0; i < n; i++) part[i] = static_cast<std::uint32_t>(c % k), c /= k;
        if (!within(h, part, k, cap)) continue;
        best = std::min(best, connectivity(h, part).first);
      }
      trials++;
      const auto ex = partition_exact(h, k, cap);
      const auto he = partition(h, k, cap);
      if (std::isfinite(best)) {
        feasible_cases++;
        if (ex.exact && ex.feasible && std::fabs(ex.cost - best) < 1e-9 && within(h, ex.part, k, cap)) exact_ok++;
        if (he.feasible && within(h, he.part, k, cap)) heuristic_feasible++;
        if (he.cost >= best - 1e-9) heuristic_never_below++;
        if (std::fabs(he.cost - best) < 1e-9) heuristic_equal++;
        if (best > 0) worst_ratio = std::max(worst_ratio, he.cost / best);
      } else if (!ex.feasible) {
        exact_ok++;
      }
      if (std::fabs(he.cost - connectivity(h, he.part).first) < 1e-9 && std::fabs(he.cut - connectivity(h, he.part).second) < 1e-9) reported++;
    }
    s.require("300 random hypergraphs (n ≤ 9, k ≤ 3, one or two dimensions): the branch and bound's cost is brute force's", exact_ok == trials,
              std::to_string(exact_ok) + " of " + std::to_string(trials));
    s.require("the multilevel heuristic is feasible wherever a feasible map exists, and never below the optimum",
              heuristic_feasible == feasible_cases && heuristic_never_below == feasible_cases,
              std::to_string(heuristic_feasible) + " feasible of " + std::to_string(feasible_cases));
    s.check("the share of hypergraphs where the heuristic misses the optimum", 1.0 - static_cast<double>(heuristic_equal) / feasible_cases, 0.15);
    s.check("its worst ratio to the optimum, less one", worst_ratio - 1, 1.0);
    s.require("the cost and the cut reported are those of the map returned", reported == trials);
  }

  // ---- A graph's edges as nets ---------------------------------------------------------------------------------------------------
  {
    Hypergraph g(6);
    const std::uint32_t e[][2] = {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {2, 3}};
    for (const auto& [u, v] : e) g.add_edge(u, v, 1);
    g.add_edge(0, 5, 2.5);
    const std::vector<double> cap = {3};
    const auto r = partition(g, 2, cap);
    s.require("two triangles joined by edges of weights 1 and 2.5, parts of 3: the cut is 3.5, the two triangles",
              r.feasible && std::fabs(r.cost - 3.5) < 1e-12 && std::fabs(r.cut - 3.5) < 1e-12 && r.part[0] == r.part[1] && r.part[1] == r.part[2] && r.part[0] != r.part[3]);
  }

  // ---- A planted partition -------------------------------------------------------------------------------------------------------
  {
    const std::size_t clusters = 8, size = 64, n = clusters * size;
    Hypergraph h(n);
    calx::random::Stream g(5, 9, 1, 0);
    double planted = 0;
    for (std::size_t c = 0; c < clusters; c++)
      for (std::size_t i = 0; i < size * 4; i++) {
        std::vector<std::uint32_t> pins;
        const std::size_t m = 2 + g.below(4);
        for (std::size_t j = 0; j < m; j++) pins.push_back(static_cast<std::uint32_t>(c * size + g.below(size)));
        h.add_net(pins, 1);
      }
    for (std::size_t i = 0; i < 120; i++) {
      const std::uint32_t pins[2] = {static_cast<std::uint32_t>(g.below(n)), static_cast<std::uint32_t>(g.below(n))};
      h.add_net(pins, 1);
      if (pins[0] / size != pins[1] / size) planted += 1;
    }
    // shuffle the vertex labels so that the clusters are not contiguous
    std::vector<std::uint32_t> label(n);
    for (std::uint32_t v = 0; v < n; v++) label[v] = v;
    for (std::size_t i = n; i > 1; i--) std::swap(label[i - 1], label[g.below(i)]);
    Hypergraph shuffled(n);
    for (std::size_t e = 0; e < h.nets(); e++) {
      std::vector<std::uint32_t> pins;
      for (auto v : h.net(e)) pins.push_back(label[v]);
      shuffled.add_net(pins, h.net_weight[e]);
    }
    const std::vector<double> cap = {size * 1.05};
    const auto r = partition(shuffled, clusters, cap);
    s.require("8 planted clusters of 64 with 120 random edges between them, labels shuffled: feasible, and the cost at most the planted cut",
              r.feasible && r.cost <= planted + 1e-9, std::to_string(r.cost) + " against " + std::to_string(planted) + ", " + std::to_string(r.levels) + " levels");
  }

  // ---- A grid ---------------------------------------------------------------------------------------------------------------------
  {
    const std::size_t w = 32;
    Hypergraph grid(w * w);
    for (std::uint32_t i = 0; i < w; i++)
      for (std::uint32_t j = 0; j < w; j++) {
        const std::uint32_t v = static_cast<std::uint32_t>(i * w + j);
        if (j + 1 < w) grid.add_edge(v, v + 1, 1);
        if (i + 1 < w) grid.add_edge(v, v + static_cast<std::uint32_t>(w), 1);
      }
    const std::vector<double> cap = {264};
    double sum = 0, least = 1e300;
    bool feasible = true;
    for (std::uint64_t seed = 1; seed <= 10; seed++) {
      calx::optimisation::PartitionOptions o;
      o.seed = seed;
      const auto r = partition(grid, 4, cap, o);
      sum += r.cut, least = std::min(least, r.cut);
      feasible = feasible && r.feasible;
    }
    s.require("a 32 × 32 grid into 4 parts of at most 264, from ten seeds: the best cut is 64, two straight cuts", least == 64 && feasible, std::to_string(least));
    s.check("and the mean cut against 64, relative", sum / 10 / 64 - 1, 0.2);
  }

  // ---- Two dimensions and unequal parts -------------------------------------------------------------------------------------------
  {
    const std::size_t n = 400;
    Hypergraph h(n, 2);
    calx::random::Stream g(6, 9, 2, 0);
    double t0 = 0, t1 = 0;
    for (std::size_t v = 0; v < n; v++) {
      const double w[2] = {1.0, static_cast<double>(1 + g.below(20))};  // neurons, and their synapses
      h.set_weight(v, w);
      t0 += w[0], t1 += w[1];
    }
    for (std::size_t e = 0; e < 1600; e++) {
      std::vector<std::uint32_t> pins;
      const std::uint32_t c = static_cast<std::uint32_t>(g.below(n));
      pins.push_back(c);
      for (int j = 0; j < 4; j++) pins.push_back(static_cast<std::uint32_t>((c + g.below(40)) % n));
      h.add_net(pins, 1 + g.uniform());
    }
    std::vector<double> cap;
    const double share[5] = {0.4, 0.2, 0.2, 0.15, 0.15};
    for (double sh : share) cap.push_back(std::ceil(t0 * sh * 1.08)), cap.push_back(std::ceil(t1 * sh * 1.08));
    const auto r = partition(h, 5, cap);
    s.require("400 vertices weighted in two dimensions into 5 parts of unequal capacities: every load within its capacity",
              r.feasible && within(h, r.part, 5, cap), "cost " + std::to_string(r.cost));
    std::vector<std::uint32_t> blocks(n);
    for (std::size_t v = 0; v < n; v++) blocks[v] = static_cast<std::uint32_t>(v * 5 / n);
    s.require("and its cost below that of contiguous blocks of equal size", r.cost < connectivity(h, blocks).first,
              std::to_string(r.cost) + " against " + std::to_string(connectivity(h, blocks).first));
  }

  // ---- Infeasible and refused -----------------------------------------------------------------------------------------------------
  {
    Hypergraph h(4);
    const double heavy[1] = {10};
    h.set_weight(2, heavy);
    h.add_edge(0, 1, 1);
    const std::vector<double> cap = {5};
    const auto r = partition(h, 2, cap);
    s.require("a vertex heavier than any part: the result says it is not feasible", !r.feasible);
    const auto x = partition_exact(h, 2, cap);
    s.require("and so does the branch and bound", !x.feasible && !x.exact);
    bool refused = false;
    try {
      (void)partition(h, 0, cap);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    s.require("no parts is refused", refused);
    refused = false;
    try {
      const std::vector<double> wrong = {1, 2, 3};
      (void)partition(h, 2, wrong);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    s.require("capacities of the wrong length are refused", refused);
    refused = false;
    try {
      const std::uint32_t pins[2] = {0, 9};
      h.add_net(pins, 1);
    } catch (const std::out_of_range&) {
      refused = true;
    }
    s.require("a net on a vertex that does not exist is refused", refused);
  }

  return s.done();
}
