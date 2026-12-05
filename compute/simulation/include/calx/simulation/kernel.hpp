// Discrete-event simulation: components that change state at events and exchange messages over
// channels with positive latency, run sequentially or in parallel with the same result.
//
// THE MODEL. A component is a Parallel DEVS atomic model (Chow and Zeigler 1994, "Parallel DEVS: a
// parallel, hierarchical, modular modeling formalism", Proc. Winter Simulation Conference; Zeigler,
// Praehofer and Kim 2000, Theory of Modeling and Simulation, 2nd ed., ch. 6) in operational form:
//
//   - time is an integer count of ticks (Time), fine enough that every channel has a latency of at
//     least one tick; a loop of channels therefore always has positive delay, and superdense time is
//     not needed;
//   - at a time t a component takes one transition, given the bag of every message arriving at t and
//     whether t is its own scheduled time; this one call is δ_ext (inputs only), δ_int (scheduled
//     only) and δ_con (both);
//   - in its transition it may send messages on its output ports (λ) and set its next scheduled time
//     (ta) by wake_at(t') with t' > t, or passivate (ta = ∞). An external transition keeps the time
//     already scheduled unless the component changes it; an internal one consumes it.
//
// A model is a flat set of components and channels (an output port of one to an input port of
// another, with a latency ≥ 1). Hierarchy is coupled.hpp's: a coupled model is itself a component
// (closure under coupling).
//
// DETERMINISM. Within a component, the bag at t is given in a canonical order: (source, sequence,
// port), where sequence counts the source's sends. Components at one time do not see one another's
// transitions at that time (every message arrives at least a tick later), so the order in which
// they are visited cannot change anything. Hence a run depends only on the model, its components'
// own determinism and their keyed randomness (calx::random::Stream), never on the partition into
// logical processes or the number of threads (parallel.hpp; Proposition P2 of the infrastructure's
// neuromorphic machines).
//
// PARTITIONS. The components are divided into logical processes (LPs). The lookahead L is the least
// latency of a channel between two LPs (∞ when none crosses). The run advances in windows
// [W, W + L): within a window each LP processes its own events alone, since nothing sent from
// another LP in the window can arrive before W + L; at the window's end the messages between LPs are
// exchanged, and the next window starts at the earliest pending event (empty windows are skipped).
// This is the synchronous conservative scheme with lookahead (Chandy and Misra 1979, IEEE Trans.
// Software Eng. 5, 440–452; Nicol 1993, J. ACM 40, 304–333; Fujimoto 2000, Parallel and Distributed
// Simulation Systems, ch. 3), the scheme the neuroscience domain's spiking networks use with the
// shortest synaptic delay.
//
// THE RECORD. The kernel keeps, for each component, a digest of what it was given (each input's time,
// source, sequence and port, and each scheduled transition), so that two runs can be compared
// exactly without comparing payloads; components compare their payloads themselves.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace calx::simulation {

using Time = std::int64_t;
inline constexpr Time never = std::numeric_limits<Time>::max();
using Id = std::uint32_t;
using Port = std::uint16_t;

// One message as delivered: the time it arrives, who sent it, the sender's count of sends, the port
// it arrives on, and what it carries.
template <class M>
struct Input {
  Time time = 0;
  Id source = 0;
  std::uint64_t sequence = 0;
  Port port = 0;
  M payload{};
};

template <class M>
class Context;

template <class M>
class Component {
 public:
  virtual ~Component() = default;
  // At time 0, before any event: may send and wake.
  virtual void initialise(Context<M>&) {}
  // The transition at ctx.now(): `inputs` is the bag of messages arriving now, in canonical order;
  // `internal` says whether now is the time this component scheduled.
  virtual void step(Context<M>& ctx, std::span<const Input<M>> inputs, bool internal) = 0;
  // A copy of this component in its present state, for snapshots; components that cannot be copied
  // leave it, and a snapshot of a model holding them is refused.
  virtual std::unique_ptr<Component> clone() const { return nullptr; }
};

struct Channel {
  Id to = 0;
  Port port = 0;
  Time latency = 1;
};

// A flat model: components and the channels between their ports.
template <class M>
class Model {
 public:
  Id add(std::unique_ptr<Component<M>> c, std::string name = {}) {
    if (!c) throw std::invalid_argument("calx::simulation::Model::add: a component is required");
    if (components_.size() >= std::numeric_limits<Id>::max()) throw std::length_error("calx::simulation::Model::add: too many components");
    components_.push_back(std::move(c));
    names_.push_back(name.empty() ? "component " + std::to_string(components_.size() - 1) : std::move(name));
    out_.emplace_back();
    return static_cast<Id>(components_.size() - 1);
  }
  // A channel from output port `out` of `from` to input port `in` of `to`, of latency ≥ 1 tick.
  void connect(Id from, Port out, Id to, Port in, Time latency) {
    if (from >= size() || to >= size()) throw std::out_of_range("calx::simulation::Model::connect: no such component");
    if (latency < 1)
      throw std::invalid_argument("calx::simulation::Model::connect: the channel from " + names_[from] + " to " + names_[to] +
                                  " has latency " + std::to_string(latency) + "; every channel needs at least one tick");
    auto& ports = out_[from];
    if (ports.size() <= out) ports.resize(static_cast<std::size_t>(out) + 1);
    ports[out].push_back({to, in, latency});
  }
  std::size_t size() const { return components_.size(); }
  const std::string& name(Id i) const { return names_.at(i); }
  Component<M>& component(Id i) { return *components_.at(i); }
  const Component<M>& component(Id i) const { return *components_.at(i); }
  // The channels leaving output port `out` of `from`.
  std::span<const Channel> channels(Id from, Port out) const {
    const auto& ports = out_.at(from);
    if (out >= ports.size()) return {};
    return ports[out];
  }
  std::size_t output_ports(Id from) const { return out_.at(from).size(); }

 private:
  template <class>
  friend class Simulation;
  std::vector<std::unique_ptr<Component<M>>> components_;
  std::vector<std::string> names_;
  std::vector<std::vector<std::vector<Channel>>> out_;  // [component][output port] → channels
};

namespace detail {

// A pending event in an LP: a message (kind 0) or a scheduled transition (kind 1).
template <class M>
struct Pending {
  Time time = 0;
  Id dest = 0;
  std::uint8_t kind = 0;
  Id source = 0;
  std::uint64_t sequence = 0;  // for a message, the sender's count; for a wake, the generation
  Port port = 0;
  M payload{};
};

// The heap's order: earliest time first, then destination (any fixed order would do).
template <class M>
struct Later {
  bool operator()(const Pending<M>& a, const Pending<M>& b) const {
    if (a.time != b.time) return a.time > b.time;
    return a.dest > b.dest;
  }
};

inline std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
  // A 64-bit mixing step (the finaliser of splitmix64 applied to h ^ v), order-sensitive.
  std::uint64_t z = h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

}  // namespace detail

template <class M>
class Simulation;

// What a component may do in its transition.
template <class M>
class Context {
 public:
  Time now() const { return now_; }
  Id self() const { return self_; }
  // Sends `payload` along every channel leaving output port `out`.
  void send(Port out, M payload) { sim_->send(self_, out, std::move(payload), now_); }
  // Schedules the next transition at t > now, replacing any time already scheduled.
  void wake_at(Time t) {
    if (t <= now_)
      throw std::logic_error("calx::simulation: " + sim_->model().name(self_) + " asked to wake at " + std::to_string(t) +
                             ", not after now (" + std::to_string(now_) + ")");
    sim_->schedule(self_, t);
  }
  // No transition is scheduled (ta = ∞).
  void passivate() { sim_->unschedule(self_); }
  // The time now scheduled, or `never`.
  Time scheduled() const { return sim_->state_[self_].wake; }

 private:
  friend class Simulation<M>;
  Context(Simulation<M>* s, Id self, Time now) : sim_(s), self_(self), now_(now) {}
  Simulation<M>* sim_;
  Id self_;
  Time now_;
};

struct Statistics {
  std::uint64_t messages = 0;     // messages delivered
  std::uint64_t transitions = 0;  // component transitions taken
  std::uint64_t windows = 0;      // windows of the conservative scheme
};

}  // namespace calx::simulation
