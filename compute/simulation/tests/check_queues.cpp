// Checks of calx/simulation against queueing theory's closed forms, and of its determinism on a stochastic model.
//
// One unit of time is 10^6 ticks; every channel has a latency of one tick, a millionth of a unit.
//
// - M/M/1 (Poisson arrivals at λ = 0.5, exponential service at μ = 1): the mean sojourn is 1/(μ − λ) = 2 and the server is busy a
//   fraction ρ = λ/μ = 0.5 of the time (Kleinrock 1975, Queueing Systems I, eq. 3.26).
// - M/D/1 (the same arrivals, service of exactly 1): the mean wait in queue is ρ/(2μ(1 − ρ)) = 0.5, by Pollaczek and Khinchine's
//   formula (Kleinrock 1975, eq. 5.73), so the mean sojourn is 1.5.
// - Two M/M/1 stations in tandem (μ₁ = 1, μ₂ = 0.8): by Burke's theorem the departures of the first are Poisson, and by Jackson's
//   theorem the mean sojourn through both is 1/(μ₁ − λ) + 1/(μ₂ − λ) = 2 + 10/3 (Kleinrock 1975, §4.8).
//
// Each estimate is compared with its closed form within four standard errors by 40 batch means, and within 4% of it.
// - A shorter run of the tandem in three logical processes on three threads gives the digest and the mean of the same run in one,
//   bit for bit (the lookahead is one tick, so it advances in about one window per instant of an event).

#include <calx/simulation/simulation.hpp>

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <cmath>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace sim = calx::simulation;
using sim::Time;

namespace {

constexpr double unit = 1e6;  // ticks per unit of time

Time ticks(double t) { return std::max<Time>(1, static_cast<Time>(std::llround(t * unit))); }

// A message is a job, carrying the tick at which it entered the system.
using Job = Time;

struct Source : sim::Component<Job> {
  calx::random::Stream rng;
  double rate;
  Source(double r, std::uint32_t label) : rng(20261206, label, 7, 0), rate(r) {}
  void initialise(sim::Context<Job>& ctx) override { ctx.wake_at(ticks(rng.exponential() / rate)); }
  void step(sim::Context<Job>& ctx, std::span<const sim::Input<Job>>, bool internal) override {
    if (!internal) return;
    ctx.send(0, ctx.now());
    ctx.wake_at(ctx.now() + ticks(rng.exponential() / rate));
  }
};

// One server, first come first served; service times exponential of rate μ, or exactly 1/μ.
struct Server : sim::Component<Job> {
  calx::random::Stream rng;
  double rate;
  bool deterministic;
  std::deque<Job> queue;
  bool busy = false;
  Time busy_since = 0;
  double busy_time = 0;  // in ticks
  Server(double r, bool d, std::uint32_t label) : rng(20261206, label, 8, 0), rate(r), deterministic(d) {}
  void begin(sim::Context<Job>& ctx) {
    busy = true;
    busy_since = ctx.now();
    ctx.wake_at(ctx.now() + ticks(deterministic ? 1 / rate : rng.exponential() / rate));
  }
  void step(sim::Context<Job>& ctx, std::span<const sim::Input<Job>> in, bool internal) override {
    if (internal) {  // a service ends: the job leaves
      ctx.send(0, queue.front());
      queue.pop_front();
      busy = false;
      busy_time += static_cast<double>(ctx.now() - busy_since);
    }
    for (const auto& x : in) queue.push_back(x.payload);
    if (!busy && !queue.empty()) begin(ctx);
  }
};

// Collects sojourn times (in units) of jobs that entered after a warm-up, in batches by entry time.
struct Sink : sim::Component<Job> {
  Time warm, end;
  std::vector<double> sum, count;
  Sink(Time w, Time e, std::size_t batches) : warm(w), end(e), sum(batches), count(batches) {}
  void step(sim::Context<Job>& ctx, std::span<const sim::Input<Job>> in, bool) override {
    for (const auto& x : in) {
      if (x.payload < warm || x.payload >= end) continue;
      const auto b = static_cast<std::size_t>((x.payload - warm) * static_cast<Time>(sum.size()) / (end - warm));
      sum[b] += static_cast<double>(ctx.now() - x.payload) / unit;
      count[b] += 1;
    }
  }
  // The mean and its standard error by batch means.
  std::pair<double, double> mean() const {
    double total = 0, n = 0;
    for (std::size_t b = 0; b < sum.size(); b++) total += sum[b], n += count[b];
    const double m = total / n;
    double v = 0;
    for (std::size_t b = 0; b < sum.size(); b++) {
      const double d = sum[b] / count[b] - m;
      v += d * d;
    }
    const double k = static_cast<double>(sum.size());
    return {m, std::sqrt(v / (k - 1) / k)};
  }
};

struct Result {
  double mean, se, busy1, busy2;
  std::uint64_t digest;
  sim::Statistics stats;
};

// A source, one or two stations and a sink, run to `horizon` units; the sink counts jobs that entered in [warm, horizon − drain).
Result run(double lambda, double mu1, double mu2, bool deterministic, double horizon, std::vector<std::uint32_t> partition = {}, std::size_t threads = 1) {
  const bool tandem = mu2 > 0;
  const Time warm = ticks(1000), end = ticks(horizon - 200);
  sim::Model<Job> m;
  const auto src = m.add(std::make_unique<Source>(lambda, 1), "source");
  auto s1 = std::make_unique<Server>(mu1, deterministic, 2);
  auto* p1 = s1.get();
  const auto a = m.add(std::move(s1), "station 1");
  Server* p2 = nullptr;
  sim::Id last = a;
  if (tandem) {
    auto s2 = std::make_unique<Server>(mu2, deterministic, 3);
    p2 = s2.get();
    last = m.add(std::move(s2), "station 2");
    m.connect(a, 0, last, 0, 1);
  }
  auto k = std::make_unique<Sink>(warm, end, 40);
  auto* pk = k.get();
  const auto sink = m.add(std::move(k), "sink");
  m.connect(src, 0, a, 0, 1);
  m.connect(last, 0, sink, 0, 1);
  if (!partition.empty() && partition.size() != m.size()) partition.resize(m.size(), 0);
  sim::Simulation<Job> simulation(m, partition, threads);
  simulation.run_until(ticks(horizon));
  const auto [mean, se] = pk->mean();
  const double span = static_cast<double>(ticks(horizon));
  return {mean, se, p1->busy_time / span, p2 ? p2->busy_time / span : 0, simulation.digest(), simulation.statistics()};
}

void compare(calx::verification::Suite& s, const std::string& name, const Result& r, double exact) {
  const double z = (r.mean - exact) / r.se;
  s.check(name + ": the mean sojourn against " + std::to_string(exact) + ", in standard errors (" + std::to_string(r.mean) + " ± " + std::to_string(r.se) + ")", z, 4);
  s.check(name + ": relative error of the mean sojourn", (r.mean - exact) / exact, 0.04);
}

}  // namespace

int main() {
  calx::verification::Suite s;
  const double horizon = 400000;  // units: about 200,000 jobs

  const auto mm1 = run(0.5, 1, 0, false, horizon);
  compare(s, "M/M/1, λ = 0.5, μ = 1", mm1, 2.0);
  s.check("M/M/1: the server's busy fraction against ρ = 0.5", mm1.busy1 - 0.5, 0.01);

  const auto md1 = run(0.5, 1, 0, true, horizon);
  compare(s, "M/D/1, λ = 0.5, μ = 1 (Pollaczek–Khinchine)", md1, 1.5);

  const auto tandem = run(0.5, 1, 0.8, false, horizon);
  compare(s, "two M/M/1 stations in tandem, μ = 1 and 0.8 (Jackson)", tandem, 2.0 + 10.0 / 3.0);
  s.check("tandem: the second server's busy fraction against λ/μ₂ = 0.625", tandem.busy2 - 0.625, 0.01);

  const auto one = run(0.5, 1, 0.8, false, 20000);
  const auto spread = run(0.5, 1, 0.8, false, 20000, {0, 1, 2, 0}, 3);
  s.require("the tandem to 20,000 units in three processes on three threads: the digest of the run in one", spread.digest == one.digest);
  s.require("and the same mean sojourn, bit for bit, and the same counts of messages and transitions",
            spread.mean == one.mean && spread.stats.messages == one.stats.messages && spread.stats.transitions == one.stats.transitions);
  s.require("in one process one window; in three, about one window for each instant of an event", one.stats.windows == 1 && spread.stats.windows > 20000,
            std::to_string(spread.stats.windows) + " windows");

  return s.done();
}
