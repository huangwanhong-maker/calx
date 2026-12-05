// The quadratic assignment problem: placing n facilities at distinct locations among m ≥ n, minimising traffic times distance.
//
// THE PROBLEM (Koopmans and Beckmann 1957, Econometrica 25, 53–76). Given a flow F (n × n: what facility a sends to facility b)
// and a distance D (m × m between locations), find an injection π: facilities → locations minimising
//
//     C(π) = Σ_{a, b} F_ab D_{π(a) π(b)}.
//
// Placing the parts of a partitioned computation on the cores of a machine, with F their traffic and D the hops between cores, is
// such a problem. It is NP-hard, and hard in practice beyond about thirty facilities (Burkard, Dell'Amico and Martello 2012,
// Assignment Problems, rev. ed., SIAM, ch. 7–8).
//
// WHAT IS GIVEN.
//   - gilmore_lawler: the Gilmore–Lawler lower bound (Gilmore 1962, J. SIAM 10, 305–313; Lawler 1963, Manage. Sci. 9, 586–599):
//     F padded with dummy facilities to m × m; for each facility i and location j, l_ij = F_ii D_jj plus the least scalar product
//     of row i of F and row j of D off their diagonals (the one sorted increasing against the other decreasing); the bound is the
//     least-cost linear assignment of l (the Hungarian method of assignment.hpp). Valid for any F and D, symmetric or not.
//   - qap_exact: the optimum by branch and bound over facilities in decreasing order of traffic, pruned by the cost among those
//     placed (valid when F, D ≥ 0; otherwise every injection is enumerated); for small n.
//   - qap_local: local search by pairwise exchanges and moves to free locations, each improving move taken at once, its change
//     of cost computed in O(n) (Taillard 1991, Parallel Comput. 17, 443–455, eq. for Δ(π, r, s)), until no move improves.
//   - place: a greedy construction (facilities by decreasing traffic, each at the free location adding least cost to those
//     placed, the first at the location of least total distance), local search, and iterated local search by deterministic
//     random exchanges, with the bound; exact when n ≤ 8 (by qap_exact) or when the cost meets the bound.

#pragma once

#include <calx/linalg/rectangular.hpp>
#include <calx/optimisation/assignment.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace calx::optimisation {

struct Placement {
  std::vector<std::size_t> location;  // π(a): the location of facility a
  double cost = 0;                    // C(π)
  double bound = 0;                   // the Gilmore–Lawler lower bound
  bool exact = false;                 // proved optimal
};

namespace detail_qap {

inline void check(const calx::linalg::Rectangular& F, const calx::linalg::Rectangular& D, const char* who) {
  if (F.rows != F.cols || D.rows != D.cols) throw std::invalid_argument(std::string(who) + ": square flow and distance matrices");
  if (F.rows > D.rows) throw std::invalid_argument(std::string(who) + ": no more facilities than locations");
  for (double x : F.a)
    if (!std::isfinite(x)) throw std::invalid_argument(std::string(who) + ": finite flows");
  for (double x : D.a)
    if (!std::isfinite(x)) throw std::invalid_argument(std::string(who) + ": finite distances");
}

inline std::uint64_t splitmix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// The change of cost when facilities r and s exchange locations.
inline double swap_delta(const calx::linalg::Rectangular& F, const calx::linalg::Rectangular& D, const std::vector<std::size_t>& pi, std::size_t r, std::size_t s) {
  const std::size_t n = F.rows, p = pi[r], q = pi[s];
  double delta = (F(r, r) - F(s, s)) * (D(q, q) - D(p, p)) + (F(r, s) - F(s, r)) * (D(q, p) - D(p, q));
  for (std::size_t k = 0; k < n; k++) {
    if (k == r || k == s) continue;
    const std::size_t t = pi[k];
    delta += (F(r, k) - F(s, k)) * (D(q, t) - D(p, t)) + (F(k, r) - F(k, s)) * (D(t, q) - D(t, p));
  }
  return delta;
}

// The change of cost when facility r moves from its location to the free location q.
inline double move_delta(const calx::linalg::Rectangular& F, const calx::linalg::Rectangular& D, const std::vector<std::size_t>& pi, std::size_t r, std::size_t q) {
  const std::size_t n = F.rows, p = pi[r];
  double delta = F(r, r) * (D(q, q) - D(p, p));
  for (std::size_t k = 0; k < n; k++) {
    if (k == r) continue;
    const std::size_t t = pi[k];
    delta += F(r, k) * (D(q, t) - D(p, t)) + F(k, r) * (D(t, q) - D(t, p));
  }
  return delta;
}

}  // namespace detail_qap

inline double qap_cost(const calx::linalg::Rectangular& F, const calx::linalg::Rectangular& D, std::span<const std::size_t> pi) {
  detail_qap::check(F, D, "calx::optimisation::qap_cost");
  const std::size_t n = F.rows;
  if (pi.size() != n) throw std::invalid_argument("calx::optimisation::qap_cost: a location for every facility");
  std::vector<char> used(D.rows, 0);
  for (auto j : pi) {
    if (j >= D.rows || used[j]) throw std::invalid_argument("calx::optimisation::qap_cost: distinct locations");
    used[j] = 1;
  }
  double c = 0;
  for (std::size_t a = 0; a < n; a++)
    for (std::size_t b = 0; b < n; b++) c += F(a, b) * D(pi[a], pi[b]);
  return c;
}

inline double gilmore_lawler(const calx::linalg::Rectangular& F, const calx::linalg::Rectangular& D) {
  detail_qap::check(F, D, "calx::optimisation::gilmore_lawler");
  const std::size_t n = F.rows, m = D.rows;
  if (n == 0) return 0;
  std::vector<std::vector<double>> f(m), dd(m);
  for (std::size_t i = 0; i < m; i++) {
    for (std::size_t j = 0; j < m; j++) {
      if (j == i) continue;
      f[i].push_back(i < n && j < n ? F(i, j) : 0.0);
      dd[i].push_back(D(i, j));
    }
    std::sort(f[i].begin(), f[i].end());
    std::sort(dd[i].begin(), dd[i].end(), std::greater<double>());
  }
  calx::linalg::Rectangular l(m, m);
  for (std::size_t i = 0; i < m; i++)
    for (std::size_t j = 0; j < m; j++) {
      double s = (i < n ? F(i, i) : 0.0) * D(j, j);
      for (std::size_t k = 0; k + 1 < m; k++) s += f[i][k] * dd[j][k];
      l(i, j) = s;
    }
  return assignment(l).cost;
}

// The optimum by branch and bound (refused above 12 facilities). `exact` is false if `nodes` were spent first.
inline Placement qap_exact(const calx::linalg::Rectangular& F, const calx::linalg::Rectangular& D, std::uint64_t nodes = 200'000'000) {
  detail_qap::check(F, D, "calx::optimisation::qap_exact");
  const std::size_t n = F.rows, m = D.rows;
  if (n > 12) throw std::invalid_argument("calx::optimisation::qap_exact: at most 12 facilities");
  bool nonnegative = true;
  for (double x : F.a) nonnegative = nonnegative && x >= 0;
  for (double x : D.a) nonnegative = nonnegative && x >= 0;
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::vector<double> traffic(n, 0.0);
  for (std::size_t a = 0; a < n; a++)
    for (std::size_t b = 0; b < n; b++) traffic[a] += std::fabs(F(a, b)) + std::fabs(F(b, a));
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return traffic[a] > traffic[b]; });
  Placement best;
  best.cost = std::numeric_limits<double>::infinity();
  std::vector<std::size_t> pi(n, 0);
  std::vector<char> used(m, 0);
  std::uint64_t spent = 0;
  bool complete = true;
  auto dfs = [&](auto&& self, std::size_t i, double cost) -> void {
    if (++spent > nodes) {
      complete = false;
      return;
    }
    if (i == n) {
      if (cost < best.cost) best.cost = cost, best.location = pi;
      return;
    }
    const std::size_t a = order[i];
    for (std::size_t j = 0; j < m; j++) {
      if (used[j]) continue;
      double add = F(a, a) * D(j, j);
      for (std::size_t k = 0; k < i; k++) {
        const std::size_t b = order[k];
        add += F(a, b) * D(j, pi[b]) + F(b, a) * D(pi[b], j);
      }
      if (nonnegative && cost + add >= best.cost) continue;
      used[j] = 1;
      pi[a] = j;
      self(self, i + 1, cost + add);
      used[j] = 0;
      if (!complete) return;
    }
  };
  dfs(dfs, 0, 0.0);
  if (n == 0) best.cost = 0;
  best.bound = gilmore_lawler(F, D);
  best.exact = complete;
  return best;
}

// Local search from `start` (or from location a for facility a, when empty) by improving exchanges and moves to free locations.
inline Placement qap_local(const calx::linalg::Rectangular& F, const calx::linalg::Rectangular& D, std::vector<std::size_t> start = {}) {
  detail_qap::check(F, D, "calx::optimisation::qap_local");
  const std::size_t n = F.rows, m = D.rows;
  if (start.empty()) {
    start.resize(n);
    std::iota(start.begin(), start.end(), std::size_t{0});
  }
  double cost = qap_cost(F, D, start);
  std::vector<std::size_t>& pi = start;
  std::vector<char> used(m, 0);
  for (auto j : pi) used[j] = 1;
  const double eps = 1e-12 * (1 + std::fabs(cost));
  for (bool improved = true; improved;) {
    improved = false;
    for (std::size_t r = 0; r < n; r++) {
      for (std::size_t s = r + 1; s < n; s++) {
        const double delta = detail_qap::swap_delta(F, D, pi, r, s);
        if (delta < -eps) {
          std::swap(pi[r], pi[s]);
          cost += delta;
          improved = true;
        }
      }
      for (std::size_t q = 0; q < m; q++) {
        if (used[q]) continue;
        const double delta = detail_qap::move_delta(F, D, pi, r, q);
        if (delta < -eps) {
          used[pi[r]] = 0;
          used[q] = 1;
          pi[r] = q;
          cost += delta;
          improved = true;
        }
      }
    }
  }
  Placement p;
  p.location = std::move(pi);
  p.cost = qap_cost(F, D, p.location);
  return p;
}

struct PlaceOptions {
  std::uint64_t seed = 1;
  std::size_t kicks = 200;   // iterated local search: perturbations of the best placement
  std::size_t exact_up_to = 8;
};

inline Placement place(const calx::linalg::Rectangular& F, const calx::linalg::Rectangular& D, const PlaceOptions& opt = {}) {
  detail_qap::check(F, D, "calx::optimisation::place");
  const std::size_t n = F.rows, m = D.rows;
  if (n <= opt.exact_up_to) return qap_exact(F, D);
  // Greedy construction.
  std::vector<double> traffic(n, 0.0), spread(m, 0.0);
  for (std::size_t a = 0; a < n; a++)
    for (std::size_t b = 0; b < n; b++) traffic[a] += F(a, b) + F(b, a);
  for (std::size_t i = 0; i < m; i++)
    for (std::size_t j = 0; j < m; j++) spread[i] += D(i, j) + D(j, i);
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return traffic[a] > traffic[b]; });
  std::vector<std::size_t> pi(n, 0);
  std::vector<char> used(m, 0);
  for (std::size_t i = 0; i < n; i++) {
    const std::size_t a = order[i];
    std::size_t best = m;
    double bc = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < m; j++) {
      if (used[j]) continue;
      double c = F(a, a) * D(j, j);
      for (std::size_t k = 0; k < i; k++) {
        const std::size_t b = order[k];
        c += F(a, b) * D(j, pi[b]) + F(b, a) * D(pi[b], j);
      }
      if (i == 0) c = spread[j];
      if (c < bc) bc = c, best = j;
    }
    used[best] = 1;
    pi[a] = best;
  }
  Placement bestp = qap_local(F, D, pi);
  // Iterated local search: a few random exchanges of the best, then local search; the better kept.
  std::uint64_t s = opt.seed;
  for (std::size_t t = 0; t < opt.kicks && n >= 2; t++) {
    std::vector<std::size_t> q = bestp.location;
    std::vector<char> u(m, 0);
    for (auto j : q) u[j] = 1;
    const std::size_t swaps = 2 + detail_qap::splitmix(s) % 3;
    for (std::size_t k = 0; k < swaps; k++) {
      const std::size_t a = detail_qap::splitmix(s) % n;
      const std::size_t j = detail_qap::splitmix(s) % m;
      std::size_t b = n;
      for (std::size_t c = 0; c < n; c++)
        if (q[c] == j) b = c;
      if (b < n)
        std::swap(q[a], q[b]);
      else
        u[q[a]] = 0, u[j] = 1, q[a] = j;
    }
    const Placement p = qap_local(F, D, q);
    if (p.cost < bestp.cost - 1e-12 * (1 + std::fabs(bestp.cost))) bestp = p;
  }
  bestp.bound = gilmore_lawler(F, D);
  bestp.exact = bestp.cost <= bestp.bound + 1e-9 * (1 + std::fabs(bestp.bound));
  return bestp;
}

}  // namespace calx::optimisation
