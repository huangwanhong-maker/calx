// Checks of calx/simulation/kernel.hpp and simulation.hpp: the semantics of a transition.
//
// - A clock and a recorder by hand: messages arrive at their send time plus the channel's latency, on the port the channel names.
// - One call per (time, component): a component scheduled at t that also receives at t takes one transition, told that it is
//   internal and given the bag (δ_con); an external transition keeps the time already scheduled; an internal one consumes it.
// - The canonical order: a bag is given by (source, sequence, port), whatever the order in which the messages were sent.
// - Multicast: a port with several channels delivers to each at its own latency, one sequence number for all.
// - Passivation and rescheduling: a replaced or cancelled wake is never taken.
// - Snapshots: a run interrupted, saved, continued and restored gives what an uninterrupted run gives, digest for digest.
// - Refusals: a channel of no latency, a wake that is not in the future, a partition of the wrong length, a snapshot of a
//   component that cannot be copied, a run backwards.

#include <calx/simulation/simulation.hpp>

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace sim = calx::simulation;
using sim::Time;

namespace {

// Sends its count on port 0 every `period` ticks, from `start`.
struct Clock : sim::Component<int> {
  Time start, period;
  int count = 0;
  Clock(Time s, Time p) : start(s), period(p) {}
  void initialise(sim::Context<int>& ctx) override { ctx.wake_at(start); }
  void step(sim::Context<int>& ctx, std::span<const sim::Input<int>>, bool internal) override {
    if (!internal) return;
    ctx.send(0, count++);
    ctx.wake_at(ctx.now() + period);
  }
};

// Records every input and every call.
struct Recorder : sim::Component<int> {
  struct Call {
    Time time;
    bool internal;
    std::vector<std::tuple<sim::Id, std::uint64_t, sim::Port, int>> bag;
  };
  std::vector<Call> calls;
  std::vector<Time> wakes;  // times to schedule, in turn, at each internal transition (and at initialisation)
  std::size_t next_wake = 0;
  bool keep = true;  // on an external transition, keep the scheduled time (otherwise passivate)
  void initialise(sim::Context<int>& ctx) override {
    if (next_wake < wakes.size()) ctx.wake_at(wakes[next_wake++]);
  }
  void step(sim::Context<int>& ctx, std::span<const sim::Input<int>> in, bool internal) override {
    Call c{ctx.now(), internal, {}};
    for (const auto& x : in) c.bag.emplace_back(x.source, x.sequence, x.port, x.payload);
    calls.push_back(std::move(c));
    if (internal && next_wake < wakes.size()) ctx.wake_at(wakes[next_wake++]);
    if (!internal && !keep) ctx.passivate();
  }
};

// Sends a burst of messages on its ports at one instant, in a given order.
struct Burst : sim::Component<int> {
  Time at;
  std::vector<std::pair<sim::Port, int>> sends;
  Burst(Time a, std::vector<std::pair<sim::Port, int>> s) : at(a), sends(std::move(s)) {}
  void initialise(sim::Context<int>& ctx) override { ctx.wake_at(at); }
  void step(sim::Context<int>& ctx, std::span<const sim::Input<int>>, bool internal) override {
    if (!internal) return;
    for (auto [p, v] : sends) ctx.send(p, v);
  }
};

// A random component that can be copied: on each transition it folds its bag into its state, sends on a random port with
// probability one half, and wakes after a random interval.
struct Walker : sim::Component<std::uint64_t> {
  calx::random::Stream rng;
  std::uint64_t h;
  std::size_t ports;
  Walker(std::uint32_t label, std::size_t p) : rng(20261206, label, 1, 0), h(label), ports(p) {}
  void initialise(sim::Context<std::uint64_t>& ctx) override { ctx.wake_at(1 + static_cast<Time>(rng.below(100))); }
  void step(sim::Context<std::uint64_t>& ctx, std::span<const sim::Input<std::uint64_t>> in, bool internal) override {
    for (const auto& x : in) h = sim::detail::mix(h, x.payload);
    h = sim::detail::mix(h, static_cast<std::uint64_t>(ctx.now()) * 2 + (internal ? 1 : 0));
    if (rng.uniform() < 0.5) ctx.send(static_cast<sim::Port>(rng.below(ports)), h);
    if (internal) ctx.wake_at(ctx.now() + 1 + static_cast<Time>(rng.below(200)));
  }
  std::unique_ptr<sim::Component<std::uint64_t>> clone() const override { return std::make_unique<Walker>(*this); }
};

std::unique_ptr<sim::Model<std::uint64_t>> walkers(std::size_t n, std::uint32_t seed) {
  auto m = std::make_unique<sim::Model<std::uint64_t>>();
  for (std::size_t i = 0; i < n; i++) m->add(std::make_unique<Walker>(static_cast<std::uint32_t>(i), 3));
  calx::random::Stream rng(seed, 2, 0, 0);
  for (std::size_t i = 0; i < n; i++)
    for (sim::Port p = 0; p < 3; p++)
      m->connect(static_cast<sim::Id>(i), p, static_cast<sim::Id>(rng.below(n)), static_cast<sim::Port>(rng.below(2)), 1 + static_cast<Time>(rng.below(40)));
  return m;
}

}  // namespace

int main() {
  calx::verification::Suite s;

  // ---- A clock and a recorder by hand ---------------------------------------------------------------------------------------------
  {
    sim::Model<int> m;
    const auto clock = m.add(std::make_unique<Clock>(5, 10), "clock");
    auto rec = std::make_unique<Recorder>();
    auto* r = rec.get();
    const auto recorder = m.add(std::move(rec), "recorder");
    m.connect(clock, 0, recorder, 3, 7);
    sim::Simulation<int> run(m);
    run.run_until(40);
    // The clock fires at 5, 15, 25, 35; its messages arrive at 12, 22, 32 (42 is beyond the end).
    bool ok = r->calls.size() == 3;
    for (std::size_t k = 0; ok && k < 3; k++)
      ok = r->calls[k].time == static_cast<Time>(12 + 10 * k) && !r->calls[k].internal && r->calls[k].bag.size() == 1 &&
           std::get<0>(r->calls[k].bag[0]) == clock && std::get<1>(r->calls[k].bag[0]) == k && std::get<2>(r->calls[k].bag[0]) == 3 &&
           std::get<3>(r->calls[k].bag[0]) == static_cast<int>(k);
    s.require("a clock every 10 ticks from 5, through a channel of 7 to port 3: arrivals at 12, 22, 32, each its own count", ok);
    run.run_until(45);
    s.require("continued to 45, the fourth arrives at 42", r->calls.size() == 4 && r->calls[3].time == 42);
    const auto st = run.statistics();
    s.require("statistics: 4 messages delivered; 5 transitions of the clock (5 to 45) and 4 of the recorder", st.messages == 4 && st.transitions == 9, std::to_string(st.transitions));
    s.require("one process: the lookahead is infinite", run.lookahead() == sim::never && run.processes() == 1);
  }

  // ---- One call per (time, component) ---------------------------------------------------------------------------------------------
  {
    sim::Model<int> m;
    const auto clock = m.add(std::make_unique<Clock>(1, 10), "clock");
    auto rec = std::make_unique<Recorder>();
    auto* r = rec.get();
    r->wakes = {11, 30};  // scheduled at 11, when the clock's first message arrives (1 + 10), then at 30
    const auto recorder = m.add(std::move(rec), "recorder");
    m.connect(clock, 0, recorder, 0, 10);
    sim::Simulation<int> run(m);
    run.run_until(35);
    // Calls: 11 (internal and the message: confluent), 21 (external), 30 (internal), 31 (external).
    bool ok = r->calls.size() == 4 && r->calls[0].time == 11 && r->calls[0].internal && r->calls[0].bag.size() == 1 && r->calls[1].time == 21 &&
              !r->calls[1].internal && r->calls[2].time == 30 && r->calls[2].internal && r->calls[2].bag.empty() && r->calls[3].time == 31 &&
              !r->calls[3].internal;
    s.require("scheduled at 11 and receiving at 11: one call, internal, with the bag; an external transition at 21 keeps the wake at 30", ok);
  }
  {
    sim::Model<int> m;
    const auto clock = m.add(std::make_unique<Clock>(1, 10), "clock");
    auto rec = std::make_unique<Recorder>();
    auto* r = rec.get();
    r->wakes = {30};
    r->keep = false;  // an external transition passivates
    const auto recorder = m.add(std::move(rec), "recorder");
    m.connect(clock, 0, recorder, 0, 10);
    sim::Simulation<int> run(m);
    run.run_until(40);
    bool internal = false;
    for (const auto& c : r->calls) internal = internal || c.internal;
    s.require("passivated by an external transition at 11, the wake at 30 is never taken", r->calls.size() == 3 && !internal);
  }

  // ---- The canonical order and multicast ------------------------------------------------------------------------------------------
  {
    sim::Model<int> m;
    auto rec = std::make_unique<Recorder>();
    auto* r = rec.get();
    const auto recorder = m.add(std::move(rec), "recorder");
    const auto b = m.add(std::make_unique<Burst>(4, std::vector<std::pair<sim::Port, int>>{{1, 30}, {0, 10}, {1, 31}}), "b");
    const auto a = m.add(std::make_unique<Burst>(4, std::vector<std::pair<sim::Port, int>>{{0, 20}}), "a");
    m.connect(b, 0, recorder, 5, 3);
    m.connect(b, 1, recorder, 2, 3);
    m.connect(a, 0, recorder, 9, 3);
    m.connect(a, 0, recorder, 1, 3);  // multicast: the same message twice, on two ports
    sim::Simulation<int> run(m);
    run.run_until(10);
    // The bag at 7: from b (id 1): sequence 0 (30 on port 2), 1 (10 on port 5), 2 (31 on port 2); from a (id 2): sequence 0 on
    // ports 1 and 9.
    using T = std::tuple<sim::Id, std::uint64_t, sim::Port, int>;
    const std::vector<T> want = {{b, 0, 2, 30}, {b, 1, 5, 10}, {b, 2, 2, 31}, {a, 0, 1, 20}, {a, 0, 9, 20}};
    s.require("a bag of five from two sources, one multicast: given by (source, sequence, port)", r->calls.size() == 1 && r->calls[0].bag == want);
  }
  {
    sim::Model<int> m;
    auto r1 = std::make_unique<Recorder>(), r2 = std::make_unique<Recorder>();
    auto *p1 = r1.get(), *p2 = r2.get();
    const auto clock = m.add(std::make_unique<Clock>(2, 100), "clock");
    const auto x = m.add(std::move(r1)), y = m.add(std::move(r2));
    m.connect(clock, 0, x, 0, 1);
    m.connect(clock, 0, y, 0, 9);
    sim::Simulation<int> run(m);
    run.run_until(20);
    s.require("multicast at latencies 1 and 9: arrivals at 3 and 11", p1->calls.size() == 1 && p1->calls[0].time == 3 && p2->calls.size() == 1 && p2->calls[0].time == 11);
  }

  // ---- Snapshots ------------------------------------------------------------------------------------------------------------------
  {
    auto whole = walkers(40, 7);
    sim::Simulation<std::uint64_t> straight(*whole);
    straight.run_until(20000);
    const auto want = straight.digest();

    auto model = walkers(40, 7);
    sim::Simulation<std::uint64_t> run(*model, std::vector<std::uint32_t>(40, 0));
    run.run_until(7000);
    const auto saved = run.snapshot();
    run.run_until(20000);
    const auto first = run.digest();
    run.restore(saved);
    run.run_until(13000);
    const auto again = run.snapshot();
    run.run_until(20000);
    const auto second = run.digest();
    run.restore(again);
    run.run_until(20000);
    const auto third = run.digest();
    s.require("forty walkers to 20000: run straight, interrupted and saved at 7000, restored and saved again at 13000: one digest",
              first == want && second == want && third == want);
    s.require("the run is not trivial", straight.statistics().messages > 1000 && straight.statistics().transitions > 4000,
              std::to_string(straight.statistics().messages) + " messages");
  }

  // ---- Refusals -------------------------------------------------------------------------------------------------------------------
  {
    sim::Model<int> m;
    const auto a = m.add(std::make_unique<Clock>(1, 1), "a");
    const auto b = m.add(std::make_unique<Recorder>(), "b");
    bool refused = false;
    std::string what;
    try {
      m.connect(a, 0, b, 0, 0);
    } catch (const std::invalid_argument& e) {
      refused = true;
      what = e.what();
    }
    s.require("a channel of no latency is refused, naming its ends", refused && what.find("from a to b") != std::string::npos, what);
    refused = false;
    try {
      sim::Simulation<int> run(m, {0});
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    s.require("a partition that does not name every component is refused", refused);
  }
  {
    struct Early : sim::Component<int> {
      void initialise(sim::Context<int>& ctx) override { ctx.wake_at(3); }
      void step(sim::Context<int>& ctx, std::span<const sim::Input<int>>, bool) override { ctx.wake_at(ctx.now()); }
    };
    sim::Model<int> m;
    m.add(std::make_unique<Early>(), "early");
    sim::Simulation<int> run(m);
    bool refused = false;
    std::string what;
    try {
      run.run_until(10);
    } catch (const std::logic_error& e) {
      refused = true;
      what = e.what();
    }
    s.require("a wake that is not in the future is refused, naming the component", refused && what.find("early") != std::string::npos, what);
  }
  {
    sim::Model<int> m;
    m.add(std::make_unique<Clock>(1, 1), "clock");
    sim::Simulation<int> run(m);
    run.run_until(5);
    bool refused = false;
    try {
      (void)run.snapshot();
    } catch (const std::logic_error&) {
      refused = true;
    }
    s.require("a snapshot of a component that cannot be copied is refused", refused);
    refused = false;
    try {
      run.run_until(4);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    s.require("a run to a time before now is refused", refused);
  }

  return s.done();
}
