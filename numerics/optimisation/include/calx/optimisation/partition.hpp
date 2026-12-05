// Capacitated k-way partitioning of a hypergraph, minimising the connectivity of its nets.
//
// THE PROBLEM. A hypergraph has vertices with weights in d dimensions and nets (sets of vertices) with non-negative weights.
// Given k parts with capacities in each dimension, find a map part: vertices → {0, …, k−1} whose loads stay within every capacity
// and that minimises the connectivity cost
//
//     Σ_e w_e (λ_e − 1),     λ_e = the number of parts that net e touches,
//
// the (λ − 1) metric of hypergraph partitioning (Çatalyürek and Aykanat 1999, IEEE Trans. Parallel Distrib. Syst. 10, 673–693):
// the volume of communication when a net is a message from one pin multicast to the others, sent once to each other part. A
// graph is the hypergraph whose nets are its edges, and then the cost is the weight of the edges cut. The problem is NP-hard
// (it contains bin packing in its capacities and graph bisection in its cost).
//
// THE ALGORITHM. Multilevel (Hendrickson and Leland 1995; Karypis and Kumar 1998, SIAM J. Sci. Comput. 20, 359–392; for
// hypergraphs Karypis, Aggarwal, Kumar and Shekhar 1999, IEEE Trans. VLSI 7, 69–79; Schlag et al. 2016, ALENEX, for k-way
// refinement on the connectivity metric):
//
//   - coarsening: vertices are matched in pairs by the heavy-edge rating r(u, v) = Σ_{e ∋ u, v} w_e / (|e| − 1), a pair only when
//     its weight stays within a quarter of the least capacity in every dimension; nets are carried to the coarse vertices, nets of
//     one pin dropped and identical nets merged; until few vertices remain or a level shrinks by less than a tenth;
//   - initial partitioning of the coarsest hypergraph: vertices in orders of region growing, each to the part where it fits with
//     the greatest weight of nets already there (ties: the least loaded), several orders, each refined, the best kept;
//   - uncoarsening: the partition projected level by level, refined at each by k-way Fiduccia–Mattheyses passes (Fiduccia and
//     Mattheyses 1982, DAC; Sanchis 1989, IEEE Trans. Comput. 38, 62–81): the best feasible move of a boundary vertex to a part
//     its nets touch, by gain Σ_{e ∋ v} w_e ([Φ(e, from) = 1] − [Φ(e, to) = 0]) with Φ(e, p) the pins of e in p, taken in
//     order of gain (negative ones too), each vertex once a pass, rolled back to the best prefix;
//   - several independent cycles from their own seeds, the best kept (the outcome of one cycle varies much with its orders: on a
//     32 × 32 grid in four parts from 64 to about 150 cut edges).
//
// Deterministic: the orders are drawn from splitmix64 keyed by the options' seed. Capacities are hard: a move that would pass one
// is never made; if the initial partition cannot be made feasible (a vertex heavier than any part, or capacities too tight for
// the greedy packing) the result says so (feasible = false). Cost: within a pass every vertex's gains toward the parts its nets
// touch are cached, and a move updates them only through its critical nets (Φ(e, from) now 0 or 1, Φ(e, to) now 1 or 2; no other
// net changes a gain), in time proportional to those nets' pins; a vertex is then scored in time proportional to the parts it
// touches. Dense hypergraphs (nets of hundreds of pins, a random spiking network's) refine in seconds.
// The result is a heuristic's: partition_exact gives the optimum by branch and bound for small hypergraphs, for checks.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace calx::optimisation {

struct Hypergraph {
  std::size_t dimensions = 1;
  std::vector<double> weight;          // vertex v's weight in dimension d at weight[v * dimensions + d]
  std::vector<std::size_t> net_start;  // net e's pins are pins[net_start[e] .. net_start[e + 1])
  std::vector<std::uint32_t> pins;
  std::vector<double> net_weight;

  explicit Hypergraph(std::size_t vertices = 0, std::size_t dims = 1) : dimensions(dims), weight(vertices * dims, 1.0), net_start{0} {
    if (dims == 0) throw std::invalid_argument("calx::optimisation::Hypergraph: at least one dimension of weight");
  }
  std::size_t vertices() const { return weight.size() / dimensions; }
  std::size_t nets() const { return net_weight.size(); }
  std::span<const std::uint32_t> net(std::size_t e) const { return {pins.data() + net_start[e], net_start[e + 1] - net_start[e]}; }
  double vertex_weight(std::size_t v, std::size_t d) const { return weight[v * dimensions + d]; }
  void set_weight(std::size_t v, std::span<const double> w) {
    if (w.size() != dimensions) throw std::invalid_argument("calx::optimisation::Hypergraph::set_weight: one weight per dimension");
    for (std::size_t d = 0; d < dimensions; d++) {
      if (!(w[d] >= 0) || !std::isfinite(w[d])) throw std::invalid_argument("calx::optimisation::Hypergraph::set_weight: weights finite and non-negative");
      weight[v * dimensions + d] = w[d];
    }
  }
  // A net on the given pins (repeats removed), of weight w ≥ 0.
  void add_net(std::span<const std::uint32_t> p, double w) {
    if (!(w >= 0) || !std::isfinite(w)) throw std::invalid_argument("calx::optimisation::Hypergraph::add_net: a weight finite and non-negative");
    std::vector<std::uint32_t> q(p.begin(), p.end());
    std::sort(q.begin(), q.end());
    q.erase(std::unique(q.begin(), q.end()), q.end());
    for (auto v : q)
      if (v >= vertices()) throw std::out_of_range("calx::optimisation::Hypergraph::add_net: pin " + std::to_string(v) + " is not a vertex");
    pins.insert(pins.end(), q.begin(), q.end());
    net_start.push_back(pins.size());
    net_weight.push_back(w);
  }
  void add_edge(std::uint32_t u, std::uint32_t v, double w) {
    const std::uint32_t p[2] = {u, v};
    add_net(p, w);
  }
};

// Σ_e w_e (λ_e − 1) and Σ_e w_e [λ_e > 1] of a map of the vertices to parts.
inline std::pair<double, double> connectivity(const Hypergraph& h, std::span<const std::uint32_t> part) {
  if (part.size() != h.vertices()) throw std::invalid_argument("calx::optimisation::connectivity: a part for every vertex");
  double cost = 0, cut = 0;
  std::vector<std::uint32_t> seen;
  for (std::size_t e = 0; e < h.nets(); e++) {
    seen.clear();
    for (auto v : h.net(e)) seen.push_back(part[v]);
    std::sort(seen.begin(), seen.end());
    const auto lambda = static_cast<double>(std::unique(seen.begin(), seen.end()) - seen.begin());
    if (lambda > 1) cost += h.net_weight[e] * (lambda - 1), cut += h.net_weight[e];
  }
  return {cost, cut};
}

struct PartitionOptions {
  std::uint64_t seed = 1;
  std::size_t initial_tries = 8;     // orders tried for the initial partition
  std::size_t passes = 8;            // at most this many FM passes a level
  std::size_t coarsest = 0;          // stop coarsening at this many vertices (0: max(20k, 60))
  std::size_t large_net = 512;       // nets larger than this are left out of ratings and of neighbours' updates
  std::size_t cycles = 4;            // independent multilevel cycles, each from its own seed; the best kept
};

struct Partition {
  std::vector<std::uint32_t> part;
  double cost = 0;           // Σ_e w_e (λ_e − 1)
  double cut = 0;            // Σ_e w_e [λ_e > 1]
  std::vector<double> load;  // part p's load in dimension d at load[p * dimensions + d]
  bool feasible = false;     // every load within its capacity
  std::size_t levels = 0;    // levels of the multilevel scheme (1: no coarsening)
  bool exact = false;        // proved optimal (partition_exact only)
};

namespace detail_partition {

inline std::uint64_t splitmix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline std::vector<std::uint32_t> shuffled(std::size_t n, std::uint64_t seed) {
  std::vector<std::uint32_t> o(n);
  std::iota(o.begin(), o.end(), 0u);
  std::uint64_t s = seed;
  for (std::size_t i = n; i > 1; i--) std::swap(o[i - 1], o[splitmix(s) % i]);
  return o;
}

// The nets of each vertex.
struct Incidence {
  std::vector<std::size_t> start;
  std::vector<std::uint32_t> nets;
  explicit Incidence(const Hypergraph& h) : start(h.vertices() + 1, 0) {
    for (auto v : h.pins) start[v + 1]++;
    for (std::size_t v = 0; v < h.vertices(); v++) start[v + 1] += start[v];
    nets.resize(h.pins.size());
    std::vector<std::size_t> at(start.begin(), start.end() - 1);
    for (std::size_t e = 0; e < h.nets(); e++)
      for (auto v : h.net(e)) nets[at[v]++] = static_cast<std::uint32_t>(e);
  }
  std::span<const std::uint32_t> of(std::size_t v) const { return {nets.data() + start[v], start[v + 1] - start[v]}; }
};

// The state of a partition under refinement: loads, pins of each net in each part, the cost.
class Refiner {
 public:
  Refiner(const Hypergraph& h, const Incidence& inc, std::size_t k, std::span<const double> cap, std::vector<std::uint32_t>& part, std::size_t large)
      : h_(h), inc_(inc), k_(k), d_(h.dimensions), cap_(cap), part_(part), large_(large), load_(k * h.dimensions, 0.0), phi_(h.nets()) {
    for (std::size_t v = 0; v < h.vertices(); v++)
      for (std::size_t d = 0; d < d_; d++) load_[part[v] * d_ + d] += h.vertex_weight(v, d);
    for (std::size_t e = 0; e < h.nets(); e++) {
      for (auto v : h.net(e)) add(e, part[v], +1);
      cost_ += h.net_weight[e] * (static_cast<double>(phi_[e].size()) - 1) * (phi_[e].empty() ? 0 : 1);
    }
  }

  double cost() const { return cost_; }
  const std::vector<double>& load() const { return load_; }

  bool fits(std::size_t v, std::uint32_t b) const {
    for (std::size_t d = 0; d < d_; d++)
      if (load_[b * d_ + d] + h_.vertex_weight(v, d) > cap_[b * d_ + d] * (1 + 1e-12) + 1e-300) return false;
    return true;
  }
  double overload(std::uint32_t p) const {
    double o = 0;
    for (std::size_t d = 0; d < d_; d++) o += std::max(0.0, load_[p * d_ + d] - cap_[p * d_ + d]);
    return o;
  }
  bool feasible() const {
    for (std::uint32_t p = 0; p < k_; p++)
      if (overload(p) > 1e-12 * (1 + cap_[p * d_])) return false;
    return true;
  }

  std::uint32_t count(std::size_t e, std::uint32_t p) const {
    for (const auto& [q, c] : phi_[e])
      if (q == p) return c;
    return 0;
  }
  double gain(std::size_t v, std::uint32_t b) const {
    const std::uint32_t a = part_[v];
    double g = 0;
    for (auto e : inc_.of(v)) {
      if (count(e, a) == 1) g += h_.net_weight[e];
      if (count(e, b) == 0) g -= h_.net_weight[e];
    }
    return g;
  }
  // The best feasible move of v to a part its nets touch: (part, gain), or (k, −∞); ties to the lowest part. Within a pass the
  // gains come from a cache kept exact by the moves (see pass()): g(q) = base(v) − (W(v) − present(v, q)), with
  // base(v) = Σ_{e ∋ v} w_e [Φ(e, part v) = 1], W(v) = Σ_{e ∋ v} w_e and present(v, q) = Σ_{e ∋ v} w_e [Φ(e, q) > 0], so that a
  // vertex is scored in time proportional to the parts its nets touch.
  std::pair<std::uint32_t, double> best(std::size_t v) const {
    const std::uint32_t a = part_[v];
    std::pair<std::uint32_t, double> b{static_cast<std::uint32_t>(k_), -std::numeric_limits<double>::infinity()};
    for (const auto& t : touch_[v]) {
      if (t.part == a || !fits(v, t.part)) continue;
      const double g = base_[v] - (whole_[v] - t.weight);
      if (g > b.second || (g == b.second && t.part < b.first)) b = {t.part, g};
    }
    return b;
  }
  void move(std::size_t v, std::uint32_t b) {
    const std::uint32_t a = part_[v];
    if (a == b) return;
    cost_ -= gain(v, b);
    for (auto e : inc_.of(v)) {
      add(e, a, -1);
      add(e, b, +1);
    }
    for (std::size_t d = 0; d < d_; d++) {
      load_[a * d_ + d] -= h_.vertex_weight(v, d);
      load_[b * d_ + d] += h_.vertex_weight(v, d);
    }
    part_[v] = b;
  }

  // Moves vertices out of overloaded parts into parts where they fit, the best gain first, while that helps.
  void rebalance() {
    for (std::uint32_t p = 0; p < k_; p++) {
      while (overload(p) > 0) {
        std::size_t bv = h_.vertices();
        std::uint32_t bt = 0;
        double bg = -std::numeric_limits<double>::infinity();
        for (std::size_t v = 0; v < h_.vertices(); v++) {
          if (part_[v] != p) continue;
          for (std::uint32_t q = 0; q < k_; q++) {
            if (q == p || !fits(v, q)) continue;
            const double g = gain(v, q);
            if (g > bg) bg = g, bv = v, bt = q;
          }
        }
        if (bv == h_.vertices()) break;
        move(bv, bt);
      }
    }
  }

  // One k-way FM pass; returns the improvement kept.
  //
  // The gains are cached and kept exact by each move's effect on its nets. Moving v from a to b changes, for a net e ∋ v,
  // Φ(e, a) by −1 and Φ(e, b) by +1, and so a pin's terms only in four cases (Sanchis 1989): Φ(e, b) became 1 (b is now touched:
  // present(u, b) += w_e for every pin u), Φ(e, a) became 0 (present(u, a) −= w_e), Φ(e, b) became 2 (the one other pin in b loses
  // base w_e) and Φ(e, a) became 1 (the one pin left in a gains base w_e). Other nets change nothing. The cache is rebuilt at
  // every pass's start; the moves rolled back at its end are not followed by it.
  double pass() {
    const std::size_t n = h_.vertices();
    build_cache();
    struct Item {
      double gain;
      std::uint32_t v;
      std::uint32_t to;
      std::uint32_t stamp;
      bool operator<(const Item& o) const { return gain != o.gain ? gain < o.gain : v > o.v; }
    };
    std::priority_queue<Item> heap;
    std::vector<char> locked(n, 0);
    stamp_.assign(n, 0);
    for (std::size_t v = 0; v < n; v++) {
      const auto [to, g] = best(v);
      if (to < k_) heap.push({g, static_cast<std::uint32_t>(v), to, 0});
    }
    struct Done {
      std::uint32_t v, from;
    };
    std::vector<Done> moves;
    double total = 0, best_total = 0;
    std::size_t best_len = 0, since = 0;
    const std::size_t patience = std::max<std::size_t>(32, n / 16);
    const double eps = 1e-12;
    while (!heap.empty()) {
      const Item it = heap.top();
      heap.pop();
      if (locked[it.v] || it.stamp != stamp_[it.v]) continue;
      const auto [to, g] = best(it.v);
      if (to == k_) continue;
      if (g < it.gain - eps && !heap.empty() && heap.top().gain > g + eps) {
        heap.push({g, it.v, to, ++stamp_[it.v]});
        continue;
      }
      const std::uint32_t from = part_[it.v];
      move(it.v, to);
      locked[it.v] = 1;
      moves.push_back({it.v, from});
      total += g;
      if (total > best_total + eps) {
        best_total = total;
        best_len = moves.size();
        since = 0;
      } else if (++since > patience) {
        break;
      }
      // The cache follows the move; pins whose gains changed are pushed again (nets above the large size are followed by the cache
      // but their pins are not pushed). A change in what fits is caught when a vertex leaves the heap.
      auto push = [&](std::uint32_t u) {
        if (locked[u]) return;
        const auto [t2, g2] = best(u);
        if (t2 < k_) heap.push({g2, u, t2, ++stamp_[u]});
      };
      for (auto e : inc_.of(it.v)) {
        const std::uint32_t ca = count(e, from), cb = count(e, to);
        if (ca > 1 && cb > 2) continue;
        const auto pins = h_.net(e);
        const double w = h_.net_weight[e];
        const bool pushing = pins.size() <= large_;
        if (cb == 1 || ca == 0) {
          for (auto u : pins) {
            if (cb == 1) touch(u, to, +1, w);
            if (ca == 0) touch(u, from, -1, -w);
          }
          if (pushing)
            for (auto u : pins)
              if (u != it.v) push(u);
        }
        if (cb == 2)
          for (auto u : pins)
            if (u != it.v && part_[u] == to) {
              base_[u] -= w;
              if (pushing) push(u);
              break;
            }
        if (ca == 1)
          for (auto u : pins)
            if (part_[u] == from) {
              base_[u] += w;
              if (pushing) push(u);
              break;
            }
      }
      base_[it.v] = 0;
      for (auto e : inc_.of(it.v))
        if (count(e, to) == 1) base_[it.v] += h_.net_weight[e];
#ifdef CALX_PARTITION_VERIFY_CACHE
      verify_cache();
#endif
    }
    while (moves.size() > best_len) {
      move(moves.back().v, moves.back().from);
      moves.pop_back();
    }
    return best_total;
  }

  void refine(std::size_t passes) {
    for (std::size_t p = 0; p < passes; p++)
      if (pass() <= 1e-12) break;
  }

 private:
  struct Touch {
    std::uint32_t part, nets;  // a part the vertex's nets touch, and how many of its nets touch it
    double weight;             // their weight
  };
  void build_cache() {
    const std::size_t n = h_.vertices();
    base_.assign(n, 0.0), whole_.assign(n, 0.0), touch_.assign(n, {});
    // each vertex's parts gathered in a dense scratch of k entries, then kept in the order first met
    std::vector<std::uint32_t> nets(k_, 0), met;
    std::vector<double> weight(k_, 0.0);
    for (std::size_t v = 0; v < n; v++) {
      const std::uint32_t a = part_[v];
      met.clear();
      for (auto e : inc_.of(v)) {
        const double w = h_.net_weight[e];
        whole_[v] += w;
        for (const auto& [q, c] : phi_[e]) {
          if (q == a && c == 1) base_[v] += w;
          if (nets[q]++ == 0) met.push_back(q);
          weight[q] += w;
        }
      }
      auto& t = touch_[v];
      t.reserve(met.size());
      for (auto q : met) {
        t.push_back({q, nets[q], weight[q]});
        nets[q] = 0, weight[q] = 0;
      }
    }
  }
#ifdef CALX_PARTITION_VERIFY_CACHE
  // Every vertex's best move from the cache against a scan of Φ (for checks: the cost of a pass times the vertices).
  void verify_cache() const {
    for (std::size_t u = 0; u < h_.vertices(); u++) {
      const std::uint32_t a = part_[u];
      std::vector<std::uint32_t> cand;
      for (auto e : inc_.of(u))
        for (const auto& [q, c] : phi_[e])
          if (q != a) cand.push_back(q);
      std::sort(cand.begin(), cand.end());
      cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
      std::pair<std::uint32_t, double> sb{static_cast<std::uint32_t>(k_), -std::numeric_limits<double>::infinity()};
      for (auto q : cand)
        if (fits(u, q))
          if (const double g = gain(u, q); g > sb.second) sb = {q, g};
      const auto cb = best(u);
      if (cb.first != sb.first || (sb.first < k_ && std::fabs(cb.second - sb.second) > 1e-9 * (1 + std::fabs(sb.second))))
        throw std::logic_error("calx::optimisation::partition: the cached gains disagree with Φ");
    }
    ++verified_;
  }

 public:
  static inline std::uint64_t verified_ = 0;  // vertices' caches verified, by moves

 private:
#endif
  void touch(std::uint32_t v, std::uint32_t q, int nets, double w) {
    auto& t = touch_[v];
    for (std::size_t i = 0; i < t.size(); i++)
      if (t[i].part == q) {
        t[i].nets = static_cast<std::uint32_t>(static_cast<int>(t[i].nets) + nets);
        t[i].weight += w;
        if (t[i].nets == 0) {
          t[i] = t.back();
          t.pop_back();
        }
        return;
      }
    if (nets > 0) t.push_back({q, static_cast<std::uint32_t>(nets), w});
  }

  void add(std::size_t e, std::uint32_t p, int delta) {
    auto& f = phi_[e];
    for (std::size_t i = 0; i < f.size(); i++)
      if (f[i].first == p) {
        f[i].second = static_cast<std::uint32_t>(static_cast<int>(f[i].second) + delta);
        if (f[i].second == 0) {
          f[i] = f.back();
          f.pop_back();
        }
        return;
      }
    if (delta > 0) f.push_back({p, static_cast<std::uint32_t>(delta)});
  }

  const Hypergraph& h_;
  const Incidence& inc_;
  std::size_t k_, d_;
  std::span<const double> cap_;
  std::vector<std::uint32_t>& part_;
  std::size_t large_;
  std::vector<double> load_;
  std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> phi_;
  std::vector<double> base_, whole_;
  std::vector<std::vector<Touch>> touch_;
  std::vector<std::uint32_t> stamp_;
  double cost_ = 0;
};

// One level of coarsening: the coarse hypergraph and the map from fine vertices to coarse ones.
inline std::pair<Hypergraph, std::vector<std::uint32_t>> coarsen(const Hypergraph& h, const Incidence& inc, std::span<const double> limit, std::size_t large,
                                                                  std::uint64_t seed) {
  const std::size_t n = h.vertices(), d = h.dimensions;
  constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();
  std::vector<std::uint32_t> mate(n, none);
  std::vector<double> rating(n, 0.0);
  std::vector<std::uint32_t> touched;
  for (auto u : shuffled(n, seed)) {
    if (mate[u] != none) continue;
    touched.clear();
    for (auto e : inc.of(u)) {
      const auto pins = h.net(e);
      if (pins.size() < 2 || pins.size() > large) continue;
      const double r = h.net_weight[e] / static_cast<double>(pins.size() - 1);
      for (auto v : pins) {
        if (v == u || mate[v] != none) continue;
        if (rating[v] == 0) touched.push_back(v);
        rating[v] += r;
      }
    }
    std::uint32_t best = none;
    double br = 0;
    for (auto v : touched) {
      bool ok = true;
      for (std::size_t k = 0; k < d && ok; k++) ok = h.vertex_weight(u, k) + h.vertex_weight(v, k) <= limit[k];
      if (ok && (rating[v] > br || (rating[v] == br && v < best))) br = rating[v], best = v;
    }
    for (auto v : touched) rating[v] = 0;
    mate[u] = best == none ? u : best;
    if (best != none) mate[best] = u;
  }
  std::vector<std::uint32_t> map(n, none);
  std::uint32_t m = 0;
  for (std::uint32_t v = 0; v < n; v++) {
    if (map[v] != none) continue;
    map[v] = m;
    map[mate[v]] = m;
    m++;
  }
  Hypergraph c(m, d);
  std::fill(c.weight.begin(), c.weight.end(), 0.0);
  for (std::size_t v = 0; v < n; v++)
    for (std::size_t k = 0; k < d; k++) c.weight[map[v] * d + k] += h.vertex_weight(v, k);
  // Nets carried to the coarse vertices; nets of one pin dropped, identical nets merged.
  std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> by_hash;
  std::vector<std::uint32_t> q;
  for (std::size_t e = 0; e < h.nets(); e++) {
    q.clear();
    for (auto v : h.net(e)) q.push_back(map[v]);
    std::sort(q.begin(), q.end());
    q.erase(std::unique(q.begin(), q.end()), q.end());
    if (q.size() < 2) continue;
    std::uint64_t key = q.size();
    for (auto v : q) key = key * 0x100000001b3ULL ^ (v + 0x9e3779b97f4a7c15ULL);
    bool merged = false;
    for (auto f : by_hash[key]) {
      const auto pins = c.net(f);
      if (pins.size() == q.size() && std::equal(pins.begin(), pins.end(), q.begin())) {
        c.net_weight[f] += h.net_weight[e];
        merged = true;
        break;
      }
    }
    if (merged) continue;
    by_hash[key].push_back(static_cast<std::uint32_t>(c.nets()));
    c.pins.insert(c.pins.end(), q.begin(), q.end());
    c.net_start.push_back(c.pins.size());
    c.net_weight.push_back(h.net_weight[e]);
  }
  return {std::move(c), std::move(map)};
}

// A greedy partition of h in the given order of vertices: each to the part where it fits with the greatest weight of its nets
// already there, ties to the least loaded (relative to its capacity), then the lowest index; a vertex that fits nowhere goes to
// the part it would overload least.
inline std::vector<std::uint32_t> greedy(const Hypergraph& h, const Incidence& inc, std::size_t k, std::span<const double> cap, std::span<const std::uint32_t> order) {
  const std::size_t n = h.vertices(), d = h.dimensions;
  constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();
  std::vector<std::uint32_t> part(n, none);
  std::vector<double> load(k * d, 0.0), affinity(k, 0.0);
  std::vector<std::size_t> mark(k, 0);  // the last visit of a net that credited each part
  std::size_t visit = 0;
  for (auto v : order) {
    std::fill(affinity.begin(), affinity.end(), 0.0);
    for (auto e : inc.of(v)) {
      // each part present among the net's placed pins gains the net's weight once
      ++visit;
      for (auto u : h.net(e)) {
        const auto p = part[u];
        if (p == none || mark[p] == visit) continue;
        mark[p] = visit;
        affinity[p] += h.net_weight[e];
      }
    }
    std::uint32_t best = none;
    double ba = -1, bl = 0;
    std::uint32_t least = 0;
    double least_over = std::numeric_limits<double>::infinity();
    for (std::uint32_t p = 0; p < k; p++) {
      bool fits = true;
      double rel = 0, over = 0;
      for (std::size_t j = 0; j < d; j++) {
        const double after = load[p * d + j] + h.vertex_weight(v, j);
        if (after > cap[p * d + j] * (1 + 1e-12)) fits = false, over += after - cap[p * d + j];
        rel = std::max(rel, cap[p * d + j] > 0 ? load[p * d + j] / cap[p * d + j] : 1.0);
      }
      if (over < least_over) least_over = over, least = p;
      if (!fits) continue;
      if (affinity[p] > ba || (affinity[p] == ba && rel < bl)) ba = affinity[p], bl = rel, best = p;
    }
    if (best == none) best = least;
    part[v] = best;
    for (std::size_t j = 0; j < d; j++) load[best * d + j] += h.vertex_weight(v, j);
  }
  return part;
}

// An order of region growing: breadth first through the nets from a start, restarting from the next unvisited vertex of a
// shuffled order.
inline std::vector<std::uint32_t> growing(const Hypergraph& h, const Incidence& inc, std::size_t large, std::uint64_t seed) {
  const std::size_t n = h.vertices();
  std::vector<std::uint32_t> order;
  order.reserve(n);
  std::vector<char> seen(n, 0);
  for (auto s : shuffled(n, seed)) {
    if (seen[s]) continue;
    std::size_t head = order.size();
    order.push_back(s);
    seen[s] = 1;
    while (head < order.size()) {
      const auto u = order[head++];
      for (auto e : inc.of(u)) {
        const auto pins = h.net(e);
        if (pins.size() > large) continue;
        for (auto v : pins)
          if (!seen[v]) seen[v] = 1, order.push_back(v);
      }
    }
  }
  return order;
}

inline std::vector<double> capacities(std::span<const double> capacity, std::size_t k, std::size_t d, const char* who) {
  if (capacity.size() != d && capacity.size() != k * d)
    throw std::invalid_argument(std::string(who) + ": capacities for every dimension, the same for every part or one set for each part");
  std::vector<double> cap(k * d);
  for (std::size_t p = 0; p < k; p++)
    for (std::size_t j = 0; j < d; j++) cap[p * d + j] = capacity.size() == d ? capacity[j] : capacity[p * d + j];
  for (double c : cap)
    if (!(c >= 0)) throw std::invalid_argument(std::string(who) + ": capacities non-negative");
  return cap;
}

inline Partition finish(const Hypergraph& h, std::size_t k, std::span<const double> cap, std::vector<std::uint32_t> part, std::size_t levels) {
  Partition r;
  r.part = std::move(part);
  std::tie(r.cost, r.cut) = connectivity(h, r.part);
  const std::size_t d = h.dimensions;
  r.load.assign(k * d, 0.0);
  for (std::size_t v = 0; v < h.vertices(); v++)
    for (std::size_t j = 0; j < d; j++) r.load[r.part[v] * d + j] += h.vertex_weight(v, j);
  r.feasible = true;
  for (std::size_t i = 0; i < r.load.size(); i++)
    if (r.load[i] > cap[i] * (1 + 1e-9) + 1e-300) r.feasible = false;
  r.levels = levels;
  return r;
}

}  // namespace detail_partition

namespace detail_partition {

inline Partition cycle(const Hypergraph& h, std::size_t k, const std::vector<double>& cap, const PartitionOptions& opt, std::uint64_t seed) {
  const std::size_t d = h.dimensions;

  // Coarsening.
  std::vector<double> limit(d, std::numeric_limits<double>::infinity());
  for (std::size_t p = 0; p < k; p++)
    for (std::size_t j = 0; j < d; j++) limit[j] = std::min(limit[j], cap[p * d + j] / 4);
  const std::size_t coarsest = opt.coarsest ? opt.coarsest : std::max<std::size_t>(20 * k, 60);
  std::vector<Hypergraph> levels;
  std::vector<std::vector<std::uint32_t>> maps;
  levels.push_back(h);
  while (levels.back().vertices() > coarsest) {
    const Incidence inc(levels.back());
    auto [c, map] = coarsen(levels.back(), inc, limit, opt.large_net, splitmix(seed));
    if (c.vertices() * 10 > levels.back().vertices() * 9) break;
    levels.push_back(std::move(c));
    maps.push_back(std::move(map));
  }

  // Initial partitions of the coarsest, refined; the best kept (feasible first).
  const Hypergraph& top = levels.back();
  const Incidence top_inc(top);
  std::vector<std::uint32_t> best;
  double best_cost = std::numeric_limits<double>::infinity();
  bool best_feasible = false;
  for (std::size_t t = 0; t < std::max<std::size_t>(1, opt.initial_tries); t++) {
    std::vector<std::uint32_t> order;
    if (t == 0) {
      // by decreasing weight relative to the least capacity, so that the heaviest are placed while there is room
      order = shuffled(top.vertices(), splitmix(seed));
      std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        double wa = 0, wb = 0;
        for (std::size_t j = 0; j < d; j++) {
          wa = std::max(wa, top.vertex_weight(a, j) / std::max(limit[j] * 4, 1e-300));
          wb = std::max(wb, top.vertex_weight(b, j) / std::max(limit[j] * 4, 1e-300));
        }
        return wa > wb;
      });
    } else {
      order = growing(top, top_inc, opt.large_net, splitmix(seed));
    }
    auto part = greedy(top, top_inc, k, cap, order);
    Refiner r(top, top_inc, k, cap, part, opt.large_net);
    if (!r.feasible()) r.rebalance();
    r.refine(opt.passes);
    const bool feasible = r.feasible();
    const double cost = r.cost();
    if ((feasible && !best_feasible) || (feasible == best_feasible && cost < best_cost - 1e-12)) {
      best = part;
      best_cost = cost;
      best_feasible = feasible;
    }
  }

  // Uncoarsening, refined at every level.
  std::vector<std::uint32_t> part = std::move(best);
  for (std::size_t l = levels.size() - 1; l-- > 0;) {
    std::vector<std::uint32_t> fine(levels[l].vertices());
    for (std::size_t v = 0; v < fine.size(); v++) fine[v] = part[maps[l][v]];
    part = std::move(fine);
    const Incidence inc(levels[l]);
    Refiner r(levels[l], inc, k, cap, part, opt.large_net);
    if (!r.feasible()) r.rebalance();
    r.refine(opt.passes);
  }
  return finish(h, k, cap, std::move(part), levels.size());
}

}  // namespace detail_partition

// A partition of h into k parts within the capacities (one per dimension, the same for every part; or k × d, part by part),
// minimising Σ_e w_e (λ_e − 1): the best of opt.cycles independent multilevel cycles (feasible first, then the least cost).
inline Partition partition(const Hypergraph& h, std::size_t k, std::span<const double> capacity, const PartitionOptions& opt = {}) {
  using namespace detail_partition;
  if (k == 0) throw std::invalid_argument("calx::optimisation::partition: at least one part");
  const auto cap = capacities(capacity, k, h.dimensions, "calx::optimisation::partition");
  if (h.vertices() == 0) return finish(h, k, cap, {}, 1);
  if (k == 1) return finish(h, k, cap, std::vector<std::uint32_t>(h.vertices(), 0), 1);
  std::uint64_t seed = opt.seed;
  Partition best;
  for (std::size_t c = 0; c < std::max<std::size_t>(1, opt.cycles); c++) {
    Partition p = cycle(h, k, cap, opt, splitmix(seed));
    if (c == 0 || (p.feasible && !best.feasible) || (p.feasible == best.feasible && p.cost < best.cost - 1e-12)) best = std::move(p);
  }
  return best;
}

// The optimum by branch and bound, for small hypergraphs (refused above 24 vertices): vertices in order of decreasing weighted
// degree, each to every part where it fits (to the parts used so far and one more when the parts are alike), pruned when the
// cost of the nets already touched reaches the best known (partition's, at the start). `exact` is false if `nodes` were spent first.
inline Partition partition_exact(const Hypergraph& h, std::size_t k, std::span<const double> capacity, std::uint64_t nodes = 100'000'000) {
  using namespace detail_partition;
  if (k == 0) throw std::invalid_argument("calx::optimisation::partition_exact: at least one part");
  const std::size_t n = h.vertices(), d = h.dimensions;
  if (n > 24) throw std::invalid_argument("calx::optimisation::partition_exact: at most 24 vertices");
  const auto cap = capacities(capacity, k, d, "calx::optimisation::partition_exact");
  bool alike = true;
  for (std::size_t p = 1; p < k && alike; p++)
    for (std::size_t j = 0; j < d; j++) alike = alike && cap[p * d + j] == cap[j];
  const Incidence inc(h);
  std::vector<double> degree(n, 0.0);
  for (std::size_t v = 0; v < n; v++)
    for (auto e : inc.of(v)) degree[v] += h.net_weight[e];
  std::vector<std::uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return degree[a] > degree[b]; });

  Partition start = partition(h, k, capacity);
  std::vector<std::uint32_t> best = start.part;
  double best_cost = start.feasible ? start.cost : std::numeric_limits<double>::infinity();
  bool found = start.feasible;
  std::vector<std::uint32_t> part(n, 0);
  std::vector<std::uint32_t> phi(h.nets() * k, 0), placed(h.nets(), 0), lambda(h.nets(), 0);
  std::vector<double> load(k * d, 0.0);
  std::uint64_t spent = 0;
  bool complete = true;
  const double eps = 1e-12;

  auto dfs = [&](auto&& self, std::size_t i, double cost, std::uint32_t used) -> void {
    if (++spent > nodes) {
      complete = false;
      return;
    }
    if (i == n) {
      if (cost < best_cost - eps || !found) best_cost = cost, best = part, found = true;
      return;
    }
    const auto v = order[i];
    const std::uint32_t top = alike ? std::min<std::uint32_t>(static_cast<std::uint32_t>(k), used + 1) : static_cast<std::uint32_t>(k);
    for (std::uint32_t p = 0; p < top; p++) {
      bool fits = true;
      for (std::size_t j = 0; j < d && fits; j++) fits = load[p * d + j] + h.vertex_weight(v, j) <= cap[p * d + j] * (1 + 1e-12);
      if (!fits) continue;
      double add = 0;
      for (auto e : inc.of(v))
        if (phi[e * k + p] == 0 && placed[e] > 0) add += h.net_weight[e];
      if (found && cost + add >= best_cost - eps) continue;
      for (auto e : inc.of(v)) {
        if (phi[e * k + p]++ == 0) lambda[e]++;
        placed[e]++;
      }
      for (std::size_t j = 0; j < d; j++) load[p * d + j] += h.vertex_weight(v, j);
      part[v] = p;
      self(self, i + 1, cost + add, std::max(used, p + 1));
      for (std::size_t j = 0; j < d; j++) load[p * d + j] -= h.vertex_weight(v, j);
      for (auto e : inc.of(v)) {
        if (--phi[e * k + p] == 0) lambda[e]--;
        placed[e]--;
      }
      if (!complete) return;
    }
  };
  dfs(dfs, 0, 0.0, 0);
  Partition r = finish(h, k, cap, found ? best : start.part, 1);
  r.exact = complete && found;
  if (complete && !found) r.feasible = false;
  return r;
}

}  // namespace calx::optimisation
