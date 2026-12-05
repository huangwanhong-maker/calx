// Checks of calx/simulation/coupled.hpp: a coupled model is a component, and nesting changes nothing (Proposition P1 of the
// infrastructure's neuromorphic machines; Zeigler, Praehofer and Kim 2000, §7.1).
//
// A random network is built twice: nested, with some of its components inside a coupled model (and some of those inside another,
// two levels deep), and flattened, each path through a coupled model's boundary replaced by one channel whose latency is the sum
// of the latencies along it. Components fold each bag into their state without regard to its order (a nested model's bags name
// other sources), and draw from streams keyed by their own labels. Then:
//
// - every component takes the same number of transitions and ends in the same state in both;
// - so it does when the outer model is divided into logical processes on threads;
// - a coupled model's couplings are refused once it has started, and an input coupling to its own boundary is refused.

#include <calx/simulation/coupled.hpp>

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sim = calx::simulation;
using sim::Time;

namespace {

struct Node : sim::Component<std::uint64_t> {
  calx::random::Stream rng;
  std::uint64_t h;
  std::uint64_t transitions = 0;
  std::size_t ports;
  Node(std::uint32_t label, std::size_t p) : rng(20261206, label, 5, 0), h(label * 0x9e3779b97f4a7c15ULL + 1), ports(p) {}
  void initialise(sim::Context<std::uint64_t>& ctx) override { ctx.wake_at(1 + static_cast<Time>(rng.below(300))); }
  void step(sim::Context<std::uint64_t>& ctx, std::span<const sim::Input<std::uint64_t>> in, bool internal) override {
    transitions++;
    std::uint64_t bag = 0;  // a sum is blind to the order of the bag
    for (const auto& x : in) bag += sim::detail::mix(x.payload, x.port);
    h = sim::detail::mix(sim::detail::mix(h, bag), static_cast<std::uint64_t>(ctx.now()) * 2 + (internal ? 1 : 0));
    if (rng.uniform() < 0.7) ctx.send(static_cast<sim::Port>(rng.below(ports)), h);
    if (internal) ctx.wake_at(ctx.now() + 1 + static_cast<Time>(rng.below(300)));
  }
};

// The abstract network: labelled nodes, each in a group (0 the outer model, 1 a coupled model in it, 2 a coupled model in group
// 1), and edges between labels with latencies.
struct Edge {
  std::uint32_t from;
  sim::Port out;
  std::uint32_t to;
  sim::Port in;
  Time latency;
};
struct Network {
  std::vector<int> group;  // of each label
  std::vector<Edge> edges;
};

Network network(std::size_t n, std::uint64_t seed) {
  Network net;
  calx::random::Stream rng(seed, 6, 0, 0);
  for (std::size_t i = 0; i < n; i++) net.group.push_back(i < n / 2 ? 0 : (i < 3 * n / 4 ? 1 : 2));
  for (std::uint32_t i = 0; i < n; i++)
    for (sim::Port p = 0; p < 3; p++) {
      const std::size_t fan = rng.uniform() < 0.3 ? 2 : 1;
      for (std::size_t k = 0; k < fan; k++)
        net.edges.push_back({i, p, static_cast<std::uint32_t>(rng.below(n)), static_cast<sim::Port>(rng.below(2)), 5 + static_cast<Time>(rng.below(30))});
    }
  return net;
}

struct Outcome {
  std::map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>> nodes;  // label → (state, transitions)
};

// Flattened: every node in one model, every edge one channel.
Outcome flat(const Network& net, Time end, std::size_t processes, std::size_t threads) {
  sim::Model<std::uint64_t> m;
  std::vector<Node*> nodes;
  for (std::uint32_t i = 0; i < net.group.size(); i++) {
    auto node = std::make_unique<Node>(i, 3);
    nodes.push_back(node.get());
    m.add(std::move(node));
  }
  for (const auto& e : net.edges) m.connect(e.from, e.out, e.to, e.in, e.latency);
  std::vector<std::uint32_t> partition(m.size());
  for (std::size_t i = 0; i < partition.size(); i++) partition[i] = static_cast<std::uint32_t>(i % processes);
  sim::Simulation<std::uint64_t> s(m, partition, threads);
  s.run_until(end);
  Outcome o;
  for (std::uint32_t i = 0; i < nodes.size(); i++) o.nodes[i] = {nodes[i]->h, nodes[i]->transitions};
  return o;
}

// Nested: group 2 inside a coupled model C2, which is inside a coupled model C1 with group 1, inside the outer model with group 0.
// An edge between groups a and b is carried through each boundary between them; each boundary crossed outward takes `exit`
// ticks of the edge's latency (the rest is on the last channel), each crossed inward takes none.
Outcome nested(const Network& net, Time end, std::size_t processes, std::size_t threads) {
  const Time exit = 1;
  auto m0 = std::make_unique<sim::Model<std::uint64_t>>();
  auto m1 = std::make_unique<sim::Model<std::uint64_t>>();
  auto m2 = std::make_unique<sim::Model<std::uint64_t>>();
  std::vector<sim::Model<std::uint64_t>*> models = {m0.get(), m1.get(), m2.get()};
  std::vector<sim::Id> id(net.group.size());
  std::vector<Node*> nodes(net.group.size());
  for (std::uint32_t i = 0; i < net.group.size(); i++) {
    auto node = std::make_unique<Node>(i, 3);
    nodes[i] = node.get();
    id[i] = models[static_cast<std::size_t>(net.group[i])]->add(std::move(node));
  }
  // The coupled models are made now, so that their boundaries are added to m1 and m2 after the nodes.
  auto c2 = std::make_unique<sim::Coupled<std::uint64_t>>(std::move(m2));
  auto* C2 = c2.get();
  const sim::Id c2_in_1 = m1->add(std::move(c2), "C2");
  auto c1 = std::make_unique<sim::Coupled<std::uint64_t>>(std::move(m1));
  auto* C1 = c1.get();
  const sim::Id c1_in_0 = m0->add(std::move(c1), "C1");
  auto& M1 = C1->inner();
  auto& M2 = C2->inner();

  // Each edge gets its own ports on the boundaries it crosses, so that edges do not share them.
  sim::Port next1 = 0, next2 = 0;
  for (const auto& e : net.edges) {
    const int a = net.group[e.from], b = net.group[e.to];
    const sim::Id f = id[e.from], t = id[e.to];
    if (a == b) {
      models[static_cast<std::size_t>(a)]->connect(f, e.out, t, e.in, e.latency);
    } else if (a == 0 && b == 1) {
      const sim::Port p = next1++;
      m0->connect(f, e.out, c1_in_0, p, e.latency);
      C1->input(p, t, e.in);
    } else if (a == 0 && b == 2) {
      const sim::Port p = next1++, q = next2++;
      m0->connect(f, e.out, c1_in_0, p, e.latency);
      C1->input(p, c2_in_1, q);
      C2->input(q, t, e.in);
    } else if (a == 1 && b == 2) {
      const sim::Port q = next2++;
      M1.connect(f, e.out, c2_in_1, q, e.latency);
      C2->input(q, t, e.in);
    } else if (a == 1 && b == 0) {
      const sim::Port p = next1++;
      C1->output(f, e.out, p, exit);
      m0->connect(c1_in_0, p, t, e.in, e.latency - exit);
    } else if (a == 2 && b == 1) {
      const sim::Port q = next2++;
      C2->output(f, e.out, q, exit);
      M1.connect(c2_in_1, q, t, e.in, e.latency - exit);
    } else if (a == 2 && b == 0) {
      const sim::Port q = next2++, p = next1++;
      C2->output(f, e.out, q, exit);
      C1->output(c2_in_1, q, p, exit);
      m0->connect(c1_in_0, p, t, e.in, e.latency - 2 * exit);
    }
  }
  (void)M2;
  std::vector<std::uint32_t> partition(m0->size());
  for (std::size_t i = 0; i < partition.size(); i++) partition[i] = static_cast<std::uint32_t>(i % processes);
  sim::Simulation<std::uint64_t> s(*m0, partition, threads);
  s.run_until(end);
  Outcome o;
  for (std::uint32_t i = 0; i < nodes.size(); i++) o.nodes[i] = {nodes[i]->h, nodes[i]->transitions};
  return o;
}

std::string compare(const Outcome& a, const Outcome& b, std::size_t& same) {
  same = 0;
  std::string first;
  for (const auto& [label, v] : a.nodes) {
    if (b.nodes.at(label) == v)
      same++;
    else if (first.empty())
      first = "first difference at node " + std::to_string(label) + ": " + std::to_string(v.second) + " against " + std::to_string(b.nodes.at(label).second) + " transitions";
  }
  return first;
}

}  // namespace

int main() {
  calx::verification::Suite s;
  const std::size_t n = 48;
  const Time end = 100000;

  for (std::uint64_t seed : {1ULL, 2ULL, 3ULL}) {
    const auto net = network(n, seed);
    const auto f = flat(net, end, 1, 1);
    const auto g = nested(net, end, 1, 1);
    std::size_t same = 0;
    const auto why = compare(f, g, same);
    std::uint64_t transitions = 0;
    for (const auto& [label, v] : f.nodes) transitions += v.second;
    s.require("network " + std::to_string(seed) + " (48 nodes, a quarter two levels deep): nested and flattened, every node's state and transitions agree",
              same == n, std::to_string(same) + " of " + std::to_string(n) + " agree, " + std::to_string(transitions) + " transitions" + (why.empty() ? "" : "; " + why));
    if (seed == 1) {
      const auto fp = flat(net, end, 4, 2);
      const auto gp = nested(net, end, 3, 3);
      std::size_t same_f = 0, same_g = 0;
      compare(f, fp, same_f);
      compare(f, gp, same_g);
      s.require("the flattened model in 4 processes on 2 threads, and the nested in 3 on 3: the same", same_f == n && same_g == n,
                std::to_string(same_f) + " and " + std::to_string(same_g) + " of " + std::to_string(n));
    }
  }

  {
    auto inner = std::make_unique<sim::Model<std::uint64_t>>();
    const auto a = inner->add(std::make_unique<Node>(0, 1));
    auto c = std::make_unique<sim::Coupled<std::uint64_t>>(std::move(inner));
    auto* C = c.get();
    bool refused = false;
    try {
      C->input(0, 1, 0);  // id 1 is the boundary
    } catch (const std::out_of_range&) {
      refused = true;
    }
    s.require("an input coupling to the coupled model's own boundary is refused", refused);
    C->output(a, 0, 0, 2);
    sim::Model<std::uint64_t> outer;
    outer.add(std::move(c));
    sim::Simulation<std::uint64_t> run(outer);
    run.run_until(10);
    refused = false;
    try {
      C->input(0, a, 0);
    } catch (const std::logic_error&) {
      refused = true;
    }
    s.require("a coupling added once the model has started is refused", refused);
  }

  return s.done();
}
