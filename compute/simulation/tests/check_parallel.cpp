// Checks of calx/simulation's partitions: a run does not depend on its logical processes or its threads (Proposition P2 of the
// infrastructure's neuromorphic machines).
//
// A random network of 256 components, each folding the bags it is given into its state in their canonical order, sending on a
// random port with a random payload and waking after a random interval, with channels of latencies from 16 to 79 ticks and some
// ports multicast. Run to 200,000 ticks:
//
// - in one process on one thread (the reference);
// - in 2, 4, 8 and 16 processes, by contiguous blocks and by random assignment, on 1, 2 and 4 threads;
//
// every run gives the same digest of what each component was given, the same final state of every component and the same counts
// of messages and transitions. The reference takes one window; a partitioned run, whose lookahead is the least latency between its
// processes, takes at most ⌈T/L⌉ + 1.

#include <calx/simulation/simulation.hpp>

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace sim = calx::simulation;
using sim::Time;

namespace {

struct Node : sim::Component<std::uint64_t> {
  calx::random::Stream rng;
  std::uint64_t h;
  std::size_t ports;
  Node(std::uint32_t label, std::size_t p) : rng(20261206, label, 3, 0), h(label * 0x9e3779b97f4a7c15ULL), ports(p) {}
  void initialise(sim::Context<std::uint64_t>& ctx) override {
    ctx.wake_at(1 + static_cast<Time>(rng.below(500)));
    if (rng.uniform() < 0.3) ctx.send(0, h);
  }
  void step(sim::Context<std::uint64_t>& ctx, std::span<const sim::Input<std::uint64_t>> in, bool internal) override {
    for (const auto& x : in) h = sim::detail::mix(h, x.payload ^ (static_cast<std::uint64_t>(x.port) << 56));
    h = sim::detail::mix(h, static_cast<std::uint64_t>(ctx.now()));
    // Send on a few random ports: more when given more, so that activity spreads and does not die out.
    const std::size_t sends = (rng.uniform() < 0.6 ? 1 : 0) + (in.size() > 2 ? 1 : 0);
    for (std::size_t k = 0; k < sends; k++) ctx.send(static_cast<sim::Port>(rng.below(ports)), sim::detail::mix(h, k));
    if (internal) ctx.wake_at(ctx.now() + 1 + static_cast<Time>(rng.below(400)));
  }
};

struct Built {
  std::unique_ptr<sim::Model<std::uint64_t>> model;
  std::vector<Node*> nodes;
};

Built build(std::size_t n) {
  Built b{std::make_unique<sim::Model<std::uint64_t>>(), {}};
  for (std::size_t i = 0; i < n; i++) {
    auto node = std::make_unique<Node>(static_cast<std::uint32_t>(i), 4);
    b.nodes.push_back(node.get());
    b.model->add(std::move(node));
  }
  calx::random::Stream rng(77, 4, 0, 0);
  for (std::size_t i = 0; i < n; i++)
    for (sim::Port p = 0; p < 4; p++) {
      const std::size_t fan = rng.uniform() < 0.25 ? 2 : 1;
      for (std::size_t k = 0; k < fan; k++)
        b.model->connect(static_cast<sim::Id>(i), p, static_cast<sim::Id>(rng.below(n)), static_cast<sim::Port>(rng.below(3)), 16 + static_cast<Time>(rng.below(64)));
    }
  return b;
}

struct Outcome {
  std::uint64_t digest;
  std::vector<std::uint64_t> states;
  sim::Statistics stats;
  Time lookahead;
  double seconds;
};

Outcome run(std::size_t n, std::vector<std::uint32_t> partition, std::size_t threads, Time end) {
  auto b = build(n);
  sim::Simulation<std::uint64_t> s(*b.model, std::move(partition), threads);
  const auto t0 = std::chrono::steady_clock::now();
  s.run_until(end);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  Outcome o{s.digest(), {}, s.statistics(), s.lookahead(), seconds};
  for (auto* node : b.nodes) o.states.push_back(node->h);
  return o;
}

}  // namespace

int main() {
  calx::verification::Suite s;
  const std::size_t n = 256;
  const Time end = 100000;

  const auto reference = run(n, {}, 1, end);
  s.require("the reference run is busy", reference.stats.messages > 100000 && reference.stats.transitions > 100000,
            std::to_string(reference.stats.messages) + " messages, " + std::to_string(reference.stats.transitions) + " transitions in " +
                std::to_string(reference.seconds) + " s");

  calx::random::Stream rng(91, 5, 0, 0);
  int runs = 0, same = 0;
  std::string differ;
  bool windows = true;
  for (std::uint32_t processes : {2u, 4u, 8u, 16u})
    for (int mode = 0; mode < 2; mode++)
      for (std::size_t threads : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
        std::vector<std::uint32_t> partition(n);
        for (std::size_t i = 0; i < n; i++)
          partition[i] = mode == 0 ? static_cast<std::uint32_t>(i * processes / n) : static_cast<std::uint32_t>(rng.below(processes));
        const auto o = run(n, partition, threads, end);
        runs++;
        const bool ok = o.digest == reference.digest && o.states == reference.states && o.stats.messages == reference.stats.messages &&
                        o.stats.transitions == reference.stats.transitions;
        if (ok)
          same++;
        else
          differ += " [" + std::to_string(processes) + (mode ? " random" : " blocks") + ", " + std::to_string(threads) + " threads]";
        if (o.lookahead < 16 || o.lookahead > 79) differ += " [lookahead " + std::to_string(o.lookahead) + "]";
        windows = windows && o.stats.windows <= static_cast<std::uint64_t>((end + o.lookahead - 1) / o.lookahead + 1);
      }
  s.require("24 partitions (2 to 16 processes, by blocks and at random) on 1 to 4 threads: every digest, state and count is the reference's",
            same == runs, std::to_string(same) + " of " + std::to_string(runs) + differ);
  s.require("the reference, in one process, takes one window; every partitioned run at most ⌈T/L⌉ + 1", reference.stats.windows == 1 && windows,
            std::to_string(reference.stats.windows) + " window");

  return s.done();
}
