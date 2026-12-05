// The simulation of a model (kernel.hpp), sequentially or in logical processes on threads.
//
// Simulation(model, partition, threads): partition[i] is the logical process of component i (empty:
// one process); the processes are placed on `threads` threads of a calx::scheduler::ThreadPool,
// process l on thread l mod threads. run_until(t) takes every event at a time ≤ t.
//
// What it guarantees: for a model whose components are deterministic given their state, their bag
// and their keyed randomness, the transitions taken, the bags given and every component's digest
// are the same for every partition and every number of threads (the argument is kernel.hpp's).
// Cost: O(log n) per message for the heap of its process; one barrier per window of the lookahead.
//
// Snapshots copy the components (Component::clone) and the pending events; restore replaces them,
// so a run can be continued from a saved point and give what an uninterrupted run gives.

#pragma once

#include <calx/scheduler/thread_pool.hpp>
#include <calx/simulation/kernel.hpp>

#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace calx::simulation {

template <class M>
class Simulation {
 public:
  explicit Simulation(Model<M>& model, std::vector<std::uint32_t> partition = {}, std::size_t threads = 1)
      : model_(model), state_(model.size()) {
    const std::size_t n = model.size();
    if (partition.empty()) partition.assign(n, 0);
    if (partition.size() != n) throw std::invalid_argument("calx::simulation::Simulation: the partition names a process for every component");
    lp_of_ = std::move(partition);
    std::uint32_t processes = 0;
    for (auto p : lp_of_) processes = std::max(processes, p + 1);
    if (n == 0) processes = 1;
    lps_.resize(processes);
    for (auto& lp : lps_) lp.outbox.resize(processes);
    // The lookahead: the least latency of a channel between two processes.
    lookahead_ = never;
    for (Id i = 0; i < n; i++)
      for (std::size_t p = 0; p < model.output_ports(i); p++)
        for (const auto& c : model.channels(i, static_cast<Port>(p)))
          if (lp_of_[c.to] != lp_of_[i]) lookahead_ = std::min(lookahead_, c.latency);
    threads_ = std::max<std::size_t>(1, std::min<std::size_t>(threads, processes));
    if (threads_ > 1) pool_ = std::make_unique<calx::scheduler::ThreadPool>(threads_);
  }

  Simulation(const Simulation&) = delete;
  Simulation& operator=(const Simulation&) = delete;

  // Takes every event at a time ≤ end (initialising the components first, at time 0).
  void run_until(Time end) {
    if (end < now_) throw std::invalid_argument("calx::simulation::run_until: the end is before now");
    if (!initialised_) initialise();
    for (;;) {
      const Time next = next_event();
      if (next == never || next > end) break;
      const Time stop = (lookahead_ == never || next > end - lookahead_) ? end + 1 : next + lookahead_;
      parallel([&](std::uint32_t l) { process(l, stop); });
      exchange();
      windows_++;
    }
    now_ = end;
  }

  // The earliest pending event, or `never`.
  Time next_event() {
    Time t = never;
    for (std::uint32_t l = 0; l < lps_.size(); l++) {
      clean(l);
      if (!lps_[l].heap.empty()) t = std::min(t, lps_[l].heap.front().time);
    }
    return t;
  }

  // A message from outside the model arriving at `dest` on `port` at time t > now (for a coupled
  // model, whose inputs reach its inner components so). `source` and `sequence` order it in the bag.
  void inject(Id dest, Port port, M payload, Time t, Id source, std::uint64_t sequence) {
    if (dest >= model_.size()) throw std::out_of_range("calx::simulation::inject: no such component");
    if (t <= now_ && initialised_) throw std::logic_error("calx::simulation::inject: a message must arrive after now");
    push(lp_of_[dest], detail::Pending<M>{t, dest, 0, source, sequence, port, std::move(payload)});
  }

  Time now() const { return now_; }
  Time lookahead() const { return lookahead_; }
  std::size_t processes() const { return lps_.size(); }
  std::size_t threads() const { return threads_; }
  const Model<M>& model() const { return model_; }
  std::uint64_t digest(Id i) const { return state_.at(i).digest; }
  // The digests of every component, combined in their order.
  std::uint64_t digest() const {
    std::uint64_t h = 0x6a09e667f3bcc908ULL;
    for (const auto& s : state_) h = detail::mix(h, s.digest);
    return h;
  }
  Statistics statistics() const {
    Statistics s;
    for (const auto& lp : lps_) {
      s.messages += lp.messages;
      s.transitions += lp.transitions;
    }
    s.windows = windows_;
    return s;
  }

  struct Snapshot {
    std::vector<std::unique_ptr<Component<M>>> components;
    std::vector<std::tuple<Time, std::uint64_t, std::uint64_t, std::uint64_t>> state;  // wake, generation, sends, digest
    std::vector<std::vector<detail::Pending<M>>> heaps;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> counts;
    Time now = 0;
    bool initialised = false;
    std::uint64_t windows = 0;
  };

  // A copy of the present state; refused when a component cannot be copied.
  Snapshot snapshot() const {
    Snapshot s;
    for (Id i = 0; i < model_.size(); i++) {
      auto c = model_.component(i).clone();
      if (!c) throw std::logic_error("calx::simulation::snapshot: " + model_.name(i) + " cannot be copied (its clone() returns nothing)");
      s.components.push_back(std::move(c));
    }
    for (const auto& st : state_) s.state.emplace_back(st.wake, st.generation, st.sends, st.digest);
    for (const auto& lp : lps_) {
      s.heaps.push_back(lp.heap);
      s.counts.emplace_back(lp.messages, lp.transitions);
    }
    s.now = now_;
    s.initialised = initialised_;
    s.windows = windows_;
    return s;
  }

  // Returns to a snapshot of this simulation (which stays usable for another restore).
  void restore(const Snapshot& s) {
    if (s.components.size() != model_.size() || s.heaps.size() != lps_.size())
      throw std::invalid_argument("calx::simulation::restore: the snapshot is of another model or partition");
    for (Id i = 0; i < model_.size(); i++) model_.components_[i] = s.components[i]->clone();
    for (std::size_t i = 0; i < state_.size(); i++)
      std::tie(state_[i].wake, state_[i].generation, state_[i].sends, state_[i].digest) = s.state[i];
    for (std::size_t l = 0; l < lps_.size(); l++) {
      lps_[l].heap = s.heaps[l];
      std::tie(lps_[l].messages, lps_[l].transitions) = s.counts[l];
      for (auto& o : lps_[l].outbox) o.clear();
    }
    now_ = s.now;
    initialised_ = s.initialised;
    windows_ = s.windows;
  }

 private:
  friend class Context<M>;

  struct State {
    Time wake = never;
    std::uint64_t generation = 0;
    std::uint64_t sends = 0;
    std::uint64_t digest = 0x243f6a8885a308d3ULL;
  };
  // Each process on a cache line of its own, so that processes on different threads do not share one (false sharing).
  struct alignas(64) Process {
    std::vector<detail::Pending<M>> heap;                  // a binary heap under detail::Later
    std::vector<std::vector<detail::Pending<M>>> outbox;  // messages for each other process
    std::vector<detail::Pending<M>> batch;
    std::vector<Input<M>> inputs;
    std::uint64_t messages = 0, transitions = 0;
  };

  const Model<M>& model() { return model_; }

  void parallel(const std::function<void(std::uint32_t)>& f) {
    const auto n = static_cast<std::uint32_t>(lps_.size());
    if (!pool_) {
      for (std::uint32_t l = 0; l < n; l++) f(l);
      return;
    }
    pool_->run([&](std::size_t t) {
      for (std::uint32_t l = static_cast<std::uint32_t>(t); l < n; l += static_cast<std::uint32_t>(threads_)) f(l);
    });
  }

  void push(std::uint32_t l, detail::Pending<M> e) {
    auto& h = lps_[l].heap;
    h.push_back(std::move(e));
    std::push_heap(h.begin(), h.end(), detail::Later<M>{});
  }

  // Drops scheduled transitions at the top of a heap that were replaced or cancelled.
  void clean(std::uint32_t l) {
    auto& h = lps_[l].heap;
    while (!h.empty() && h.front().kind == 1) {
      const auto& e = h.front();
      const auto& st = state_[e.dest];
      if (e.sequence == st.generation && e.time == st.wake) break;
      std::pop_heap(h.begin(), h.end(), detail::Later<M>{});
      h.pop_back();
    }
  }

  void initialise() {
    initialised_ = true;
    parallel([&](std::uint32_t l) {
      for (Id i = 0; i < model_.size(); i++)
        if (lp_of_[i] == l) {
          Context<M> ctx(this, i, 0);
          model_.component(i).initialise(ctx);
        }
    });
    exchange();
  }

  void send(Id from, Port out, M payload, Time now) {
    auto& st = state_[from];
    const std::uint64_t seq = st.sends++;
    const auto channels = model_.channels(from, out);
    const std::uint32_t here = lp_of_[from];
    for (std::size_t k = 0; k < channels.size(); k++) {
      const auto& c = channels[k];
      detail::Pending<M> e{now + c.latency, c.to, 0, from, seq, c.port, k + 1 == channels.size() ? std::move(payload) : payload};
      const std::uint32_t there = lp_of_[c.to];
      if (there == here)
        push(here, std::move(e));
      else
        lps_[here].outbox[there].push_back(std::move(e));
    }
  }

  void schedule(Id i, Time t) {
    auto& st = state_[i];
    st.wake = t;
    st.generation++;
    push(lp_of_[i], detail::Pending<M>{t, i, 1, 0, st.generation, 0, M{}});
  }
  void unschedule(Id i) {
    state_[i].wake = never;
    state_[i].generation++;
  }

  // Takes this process's events at times before `stop`.
  void process(std::uint32_t l, Time stop) {
    auto& lp = lps_[l];
    auto& h = lp.heap;
    const detail::Later<M> later;
    while (!h.empty() && h.front().time < stop) {
      const Time t = h.front().time;
      const Id dest = h.front().dest;
      lp.batch.clear();
      while (!h.empty() && h.front().time == t && h.front().dest == dest) {
        std::pop_heap(h.begin(), h.end(), later);
        lp.batch.push_back(std::move(h.back()));
        h.pop_back();
      }
      auto& st = state_[dest];
      bool internal = false;
      lp.inputs.clear();
      for (auto& e : lp.batch) {
        if (e.kind == 1) {
          if (e.sequence == st.generation && e.time == st.wake) internal = true;
        } else {
          lp.inputs.push_back(Input<M>{e.time, e.source, e.sequence, e.port, std::move(e.payload)});
        }
      }
      if (lp.inputs.empty() && !internal) continue;
      std::sort(lp.inputs.begin(), lp.inputs.end(), [](const Input<M>& a, const Input<M>& b) {
        return std::tie(a.source, a.sequence, a.port) < std::tie(b.source, b.sequence, b.port);
      });
      if (internal) {
        st.wake = never;
        st.generation++;
      }
      st.digest = detail::mix(st.digest, static_cast<std::uint64_t>(t));
      st.digest = detail::mix(st.digest, internal ? 1 : 0);
      for (const auto& in : lp.inputs) {
        st.digest = detail::mix(st.digest, in.source);
        st.digest = detail::mix(st.digest, in.sequence);
        st.digest = detail::mix(st.digest, in.port);
      }
      lp.messages += lp.inputs.size();
      lp.transitions++;
      Context<M> ctx(this, dest, t);
      model_.component(dest).step(ctx, std::span<const Input<M>>(lp.inputs), internal);
    }
  }

  // Moves the messages between processes into their heaps (each destination process by its thread).
  void exchange() {
    parallel([&](std::uint32_t dst) {
      for (std::uint32_t src = 0; src < lps_.size(); src++) {
        auto& box = lps_[src].outbox[dst];
        for (auto& e : box) push(dst, std::move(e));
        box.clear();
      }
    });
  }

  Model<M>& model_;
  std::vector<State> state_;
  std::vector<std::uint32_t> lp_of_;
  std::vector<Process> lps_;
  std::unique_ptr<calx::scheduler::ThreadPool> pool_;
  std::size_t threads_ = 1;
  Time lookahead_ = never;
  Time now_ = 0;
  bool initialised_ = false;
  std::uint64_t windows_ = 0;
};

}  // namespace calx::simulation
