// Checks of the partitioner's cache of gains (decision 0022), compiled with CALX_PARTITION_VERIFY_CACHE: after every move of
// every refinement pass, every vertex's best move read from the cache equals the one a scan of the nets' counts Φ gives, on
// 80 random hypergraphs of 20 to 79 vertices with small and large nets, one or two dimensions and integer weights. A disagreement throws.

#define CALX_PARTITION_VERIFY_CACHE
#include <calx/optimisation/partition.hpp>
#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <string>
#include <vector>

int main() {
  calx::verification::Suite s;
  namespace co = calx::optimisation;
  calx::random::Stream rng(20261206, 22, 0, 0);
  auto below = [&](std::uint64_t m) { return rng.next64() % m; };
  std::size_t trials = 0, faults = 0;
  double reported = 0;
  std::string first;
  for (int t = 0; t < 80; t++) {
    const std::size_t n = 20 + below(60), k = 2 + below(7), dims = 1 + below(2);
    co::Hypergraph h(n, dims);
    for (std::size_t v = 0; v < n; v++) {
      const double w[2] = {static_cast<double>(1 + below(3)), static_cast<double>(1 + below(5))};
      h.set_weight(v, std::span<const double>(w, dims));
    }
    const std::size_t nets = n + below(3 * n);
    for (std::size_t e = 0; e < nets; e++) {
      const std::size_t size = 2 + below(t % 3 == 0 ? 40 : 6);
      std::vector<std::uint32_t> pins;
      for (std::size_t i = 0; i < size; i++) pins.push_back(static_cast<std::uint32_t>(below(n)));
      h.add_net(pins, static_cast<double>(1 + below(3)));
    }
    std::vector<double> cap(dims);
    for (std::size_t d = 0; d < dims; d++) {
      double total = 0;
      for (std::size_t v = 0; v < n; v++) total += h.vertex_weight(v, d);
      cap[d] = total / static_cast<double>(k) * 1.3;
    }
    co::PartitionOptions o;
    o.seed = static_cast<std::uint64_t>(t);
    o.cycles = 2;
    try {
      const auto P = co::partition(h, k, cap, o);
      reported = std::max(reported, std::fabs(co::connectivity(h, P.part).first - P.cost));
      trials++;
    } catch (const std::logic_error& e) {
      faults++;
      if (first.empty()) first = e.what();
    }
  }
  const auto verified = co::detail_partition::Refiner::verified_;
  s.require("80 random hypergraphs: after each of " + std::to_string(verified) + " moves, every vertex's cached best move is a scan's", faults == 0 && trials == 80 && verified > 1000, first);
  s.check("and the cost reported is the map's", reported, 1e-9);
  return s.done();
}
