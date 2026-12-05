// A coupled model as a component: closure under coupling.
//
// Zeigler's theorem (Zeigler, Praehofer and Kim 2000, §7.1, for classic DEVS; Chow and Zeigler 1994
// for Parallel DEVS) says that a coupled model of DEVS components is itself equivalent to an atomic
// one, whose state is its children's states and pending events, and whose time advance is the
// earliest of theirs. Coupled<M> is that construction: it holds an inner model and runs it in an
// inner simulation; it is scheduled at the inner model's earliest pending event; at time t it hands
// its inputs to the inner components named by its external input couplings, takes the inner events
// at t, and sends on its own output ports what reached its boundary at t.
//
// Couplings: input(p, i, q) sends what arrives on the coupled model's input port p to input port q
// of inner component i, at the same time (no added latency); output(i, q, p, ℓ) sends what inner
// component i emits on output port q to the coupled model's output port p, ℓ ≥ 1 ticks later. A
// model flattened by replacing each path outer → inner by one channel of the outer latency, and each
// path inner → outer by one channel of latency ℓ plus the outer latency, gives every inner component
// the same bags at the same times (as bags: the canonical order within a bag names sources, which
// differ between the two models). That is Proposition P1, checked in check_coupled.cpp.
//
// A Coupled component is not copied by snapshots (its clone() is not provided).

#pragma once

#include <calx/simulation/simulation.hpp>

#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace calx::simulation {

template <class M>
class Coupled : public Component<M> {
 public:
  explicit Coupled(std::unique_ptr<Model<M>> inner) : inner_(std::move(inner)) {
    if (!inner_) throw std::invalid_argument("calx::simulation::Coupled: an inner model is required");
    auto b = std::make_unique<Boundary>();
    boundary_ = b.get();
    boundary_id_ = inner_->add(std::move(b), "boundary");
  }

  // What arrives on input port `outer` goes to input port `port` of inner component `inner`.
  void input(Port outer, Id inner, Port port) {
    if (sim_) throw std::logic_error("calx::simulation::Coupled::input: couplings are fixed once the model has started");
    if (inner >= inner_->size() || inner == boundary_id_) throw std::out_of_range("calx::simulation::Coupled::input: no such inner component");
    if (inputs_.size() <= outer) inputs_.resize(static_cast<std::size_t>(outer) + 1);
    inputs_[outer].push_back({inner, port});
  }
  // What inner component `inner` emits on output port `port` leaves on output port `outer`, `latency` ticks later.
  void output(Id inner, Port port, Port outer, Time latency) {
    if (sim_) throw std::logic_error("calx::simulation::Coupled::output: couplings are fixed once the model has started");
    inner_->connect(inner, port, boundary_id_, outer, latency);
  }

  Model<M>& inner() { return *inner_; }

  void initialise(Context<M>& ctx) override {
    sim_ = std::make_unique<Simulation<M>>(*inner_);
    sim_->run_until(0);
    reschedule(ctx);
  }

  void step(Context<M>& ctx, std::span<const Input<M>> inputs, bool) override {
    const Time t = ctx.now();
    if (t > 0) sim_->run_until(t - 1);
    for (const auto& in : inputs) {
      if (in.port >= inputs_.size()) continue;
      for (const auto& [id, port] : inputs_[in.port]) sim_->inject(id, port, in.payload, t, boundary_id_, injected_++);
    }
    sim_->run_until(t);
    for (auto& [time, port, payload] : boundary_->arrived) {
      if (time != t) throw std::logic_error("calx::simulation::Coupled: a message reached the boundary at another time");
      ctx.send(port, std::move(payload));
    }
    boundary_->arrived.clear();
    reschedule(ctx);
  }

 private:
  struct Boundary : Component<M> {
    std::vector<std::tuple<Time, Port, M>> arrived;
    void step(Context<M>& ctx, std::span<const Input<M>> in, bool) override {
      for (const auto& x : in) arrived.emplace_back(ctx.now(), x.port, x.payload);
    }
  };

  void reschedule(Context<M>& ctx) {
    const Time next = sim_->next_event();
    if (next == never)
      ctx.passivate();
    else
      ctx.wake_at(next);
  }

  std::unique_ptr<Model<M>> inner_;
  Boundary* boundary_ = nullptr;
  Id boundary_id_ = 0;
  std::vector<std::vector<std::pair<Id, Port>>> inputs_;
  std::unique_ptr<Simulation<M>> sim_;
  std::uint64_t injected_ = 0;
};

}  // namespace calx::simulation
