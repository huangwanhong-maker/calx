// Checks of calx/optimisation/qap.hpp: the quadratic assignment problem.
//
// - Brute force: on 300 random problems (n ≤ 7 facilities, up to two more locations; flows and distances symmetric or not, some
//   with negative entries), qap_exact's cost is the least over every injection; the Gilmore–Lawler bound is never above it; local
//   search is never below it and its reported cost is the cost of its placement; local search alone from the identity is weak
//   (it misses the optimum on about two problems in five), while place() without its exact solver, by iterated local search,
//   reaches the optimum on nearly all.
// - A ring of 16 facilities on a 4 × 4 mesh with Manhattan distances: the optimum is 32 (a Hamiltonian cycle of the mesh, both
//   directions counted); place() reaches it, and the bound is below it.
// - A star whose centre sends to 11 leaves on a line of 12 locations: the Gilmore–Lawler bound is tight, and place() proves its
//   placement optimal by meeting it.
// - Refusals: more facilities than locations, flows not square, a placement that repeats a location.

#include <calx/optimisation/qap.hpp>

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

using calx::linalg::Rectangular;
using calx::optimisation::gilmore_lawler;
using calx::optimisation::place;
using calx::optimisation::qap_cost;
using calx::optimisation::qap_exact;
using calx::optimisation::qap_local;

namespace {

double brute(const Rectangular& F, const Rectangular& D) {
  const std::size_t n = F.rows, m = D.rows;
  std::vector<std::size_t> loc(m);
  std::iota(loc.begin(), loc.end(), std::size_t{0});
  double best = std::numeric_limits<double>::infinity();
  // every permutation of the m locations; the first n are the facilities'
  do {
    double c = 0;
    for (std::size_t a = 0; a < n; a++)
      for (std::size_t b = 0; b < n; b++) c += F(a, b) * D(loc[a], loc[b]);
    best = std::min(best, c);
  } while (std::next_permutation(loc.begin(), loc.end()));
  return best;
}

}  // namespace

int main() {
  calx::verification::Suite s;
  calx::random::Stream rng(20261206, 10, 0, 0);

  {
    int trials = 0, exact = 0, bound = 0, local_above = 0, local_equal = 0, reported = 0, iterated = 0;
    for (int t = 0; t < 300; t++) {
      const std::size_t n = 1 + rng.below(7), m = n + rng.below(3);
      const bool symmetric = t % 2 == 0, negative = t % 5 == 0;
      Rectangular F(n, n), D(m, m);
      for (std::size_t a = 0; a < n; a++)
        for (std::size_t b = 0; b < n; b++) {
          const double x = static_cast<double>(rng.below(6)) - (negative ? 2.0 : 0.0);
          F(a, b) = symmetric && b < a ? F(b, a) : x;
        }
      for (std::size_t i = 0; i < m; i++)
        for (std::size_t j = 0; j < m; j++) {
          const double x = i == j ? static_cast<double>(rng.below(2)) : static_cast<double>(1 + rng.below(5));
          D(i, j) = symmetric && j < i ? D(j, i) : x;
        }
      trials++;
      const double want = brute(F, D);
      const auto e = qap_exact(F, D);
      if (e.exact && std::fabs(e.cost - want) < 1e-9 && std::fabs(qap_cost(F, D, e.location) - want) < 1e-9) exact++;
      if (gilmore_lawler(F, D) <= want + 1e-9) bound++;
      const auto l = qap_local(F, D);
      if (l.cost >= want - 1e-9) local_above++;
      if (std::fabs(l.cost - want) < 1e-9) local_equal++;
      if (std::fabs(l.cost - qap_cost(F, D, l.location)) < 1e-9) reported++;
      calx::optimisation::PlaceOptions heuristic;
      heuristic.exact_up_to = 0;
      if (std::fabs(place(F, D, heuristic).cost - want) < 1e-9) iterated++;
    }
    s.require("300 random problems (n ≤ 7, m ≤ n + 2; symmetric or not; some negative): the branch and bound's cost is brute force's", exact == trials,
              std::to_string(exact) + " of " + std::to_string(trials));
    s.require("the Gilmore–Lawler bound is never above the optimum", bound == trials, std::to_string(bound) + " of " + std::to_string(trials));
    s.require("local search from the identity is never below it, and reports the cost of its placement", local_above == trials && reported == trials);
    s.check("the share where local search alone misses the optimum", 1.0 - static_cast<double>(local_equal) / trials, 0.6);
    s.check("the share where place() by iterated local search misses it", 1.0 - static_cast<double>(iterated) / trials, 0.02);
  }

  {
    const std::size_t k = 4, n = k * k;
    Rectangular F(n, n), D(n, n);
    for (std::size_t a = 0; a < n; a++) {
      F(a, (a + 1) % n) = 1;
      F((a + 1) % n, a) = 1;
    }
    for (std::size_t i = 0; i < n; i++)
      for (std::size_t j = 0; j < n; j++)
        D(i, j) = std::fabs(static_cast<double>(i / k) - static_cast<double>(j / k)) + std::fabs(static_cast<double>(i % k) - static_cast<double>(j % k));
    const auto p = place(F, D);
    s.require("a ring of 16 on a 4 × 4 mesh: place() reaches the optimum 32", std::fabs(p.cost - 32) < 1e-12, std::to_string(p.cost));
    s.require("the bound is below it", p.bound <= 32 + 1e-12, std::to_string(p.bound));
  }

  {
    const std::size_t n = 12;
    Rectangular F(n, n), D(n, n);
    for (std::size_t b = 1; b < n; b++) F(0, b) = static_cast<double>(b);  // the centre sends b to leaf b
    for (std::size_t i = 0; i < n; i++)
      for (std::size_t j = 0; j < n; j++) D(i, j) = std::fabs(static_cast<double>(i) - static_cast<double>(j));
    const auto p = place(F, D);
    const double bound = gilmore_lawler(F, D);
    s.require("a star sending to 11 leaves on a line of 12: the bound is tight and place() proves its placement optimal", p.exact && std::fabs(p.cost - bound) < 1e-9,
              std::to_string(p.cost) + " against " + std::to_string(bound));
  }

  {
    bool refused = false;
    try {
      (void)gilmore_lawler(Rectangular(3, 3), Rectangular(2, 2));
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    s.require("more facilities than locations is refused", refused);
    refused = false;
    try {
      (void)qap_exact(Rectangular(2, 3), Rectangular(3, 3));
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    s.require("flows that are not square are refused", refused);
    refused = false;
    try {
      const std::vector<std::size_t> pi = {1, 1};
      (void)qap_cost(Rectangular(2, 2), Rectangular(3, 3), pi);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    s.require("a placement that repeats a location is refused", refused);
  }

  return s.done();
}
