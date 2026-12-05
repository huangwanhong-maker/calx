# simulation: Discrete Events, Sequential and Parallel

*Status: draft (2026-12-06, [decision 0021](../../development/decisions/0021-discrete-event-simulation.md)): components as Parallel DEVS atomic models, models of channels with positive latency, a conservative parallel simulation by windows of the lookahead on the scheduler's threads, coupled models as components, digests and snapshots.*

## 1. Purpose

Many systems are described by what happens at events: a queue when a job arrives or leaves, a processor core when a packet reaches it, a network when a message crosses a link. This module simulates such systems: components that change state at events and exchange messages over channels, run on one thread or divided among logical processes on several, with the same result either way.

It names no system. A machine of processor cores and routers, a queueing network or a market of agents is a model built from its components; what they are is the caller's.

## 2. Concepts

### 2.1 Components

A component is a Parallel DEVS atomic model (Chow and Zeigler 1994; Zeigler, Praehofer and Kim 2000, ch. 6) in operational form. Time is an integer count of ticks. At a time t a component takes **one transition**, given the bag of every message arriving at t and whether t is the time it scheduled: this one call is the external transition (inputs only), the internal transition (scheduled only) and the confluent transition (both). In its transition it may send messages on its output ports and schedule its next transition (`wake_at`, strictly later) or passivate. An external transition keeps the time already scheduled; an internal one consumes it.

### 2.2 Models and Channels

A model is a set of components and channels, each from an output port of one component to an input port of another, with a **latency of at least one tick**. A loop of channels therefore always has positive delay, so no instant needs a further order within it (superdense time is not needed), and a component never sees another's transition at the same time. Hence the order in which components at one time are visited cannot change the outcome.

Within a bag, messages are given in a canonical order: by source, by the source's count of sends, then by port.

### 2.3 Logical Processes and the Lookahead

A partition divides the components into logical processes, and the processes are run on the scheduler's thread pool. The **lookahead** L is the least latency of a channel between two processes. The run advances in windows [W, W + L): within a window each process takes its own events alone, since nothing sent from another process within the window can arrive before W + L. At the window's end the messages between processes are exchanged, and the next window begins at the earliest pending event (empty windows are skipped). This is the synchronous conservative scheme with lookahead (Chandy and Misra 1979; Nicol 1993; Fujimoto 2000, ch. 3).

**Proposition (partition invariance).** For components deterministic given their state, their bag and their keyed randomness, every component is given the same bags at the same times, and takes the same transitions, for every partition and every number of threads. *Proof sketch.* By induction on the times of events: the events at time t of a component depend only on messages sent before t (latency ≥ 1) and its own scheduled time; the window scheme takes every event of a window only after every message that can arrive in it has been delivered; the canonical order of a bag depends only on the senders' identities and counts of sends, which are the same in every run by the induction hypothesis. ∎

### 2.4 Coupled Models

A coupled model is a component (closure under coupling: Zeigler, Praehofer and Kim 2000, §7.1): `Coupled` holds an inner model and runs it in an inner simulation, wakes at the inner model's earliest event, passes its inputs to inner components at the same time, and sends what reaches its boundary on its own ports. A nested model and the model flattened from it (each path through a boundary one channel whose latency is the sum along the path) give every inner component the same bags, as bags, at the same times.

### 2.5 Digests and Snapshots

For each component the kernel keeps a digest of what it was given (each input's time, source, sequence and port, and whether the transition was scheduled), so that two runs are compared exactly without comparing payloads. A snapshot copies every component (`clone`) with the pending events; restored, the run continues as if uninterrupted.

## 3. Interface

| Header | Content |
|---|---|
| `calx/simulation/kernel.hpp` | `Time`, `Id`, `Port`, `Input<M>`, `Component<M>`, `Channel`, `Model<M>`, `Context<M>`, `Statistics` |
| `calx/simulation/simulation.hpp` | `Simulation<M>`: `run_until`, `next_event`, `inject`, `digest`, `statistics`, `snapshot`, `restore` |
| `calx/simulation/coupled.hpp` | `Coupled<M>`: a model as a component, with `input` and `output` couplings |

Target: `calx::simulation` (header-only, on `calx::scheduler`).

*Cost.* O(log n) per message for the heap of its process; two barriers per window. A partition whose lookahead is one tick takes about one window per instant at which anything happens, and gains nothing from threads; a machine whose links between partitions are long gains most.

## 4. Verification

- `check_calx_simulation_kernel` (15 checks): arrivals at send time plus latency on the named port; one call per time and component, a confluent transition told it is internal and given its bag, an external transition keeping the scheduled time, passivation; the canonical order of a bag of five from two sources with a multicast; snapshots continued and restored, digest for digest; refusals (a channel of no latency, a wake not in the future, a partition of the wrong length, a snapshot of a component that cannot be copied, a run backwards).
- `check_calx_simulation_queues` (11 checks): M/M/1, M/D/1 (Pollaczek and Khinchine) and two stations in tandem (Jackson) against their mean sojourns within four standard errors by batch means and 4%, and busy fractions against ρ; the tandem in three processes on three threads, bit for bit the run in one.
- `check_calx_simulation_parallel` (3 checks): a random network of 256 components in 2 to 16 processes, by blocks and at random, on 1 to 4 threads: every digest, state and count the reference's; the windows bounded by ⌈T/L⌉ + 1.
- `check_calx_simulation_coupled` (6 checks): three random networks with a quarter of their components two levels deep, nested and flattened, every component's state and transitions equal, also in processes on threads; refusals.

## 5. References

- Chandy, K. M. and Misra, J. (1979). Distributed simulation: a case study in design and verification of distributed programs. *IEEE Transactions on Software Engineering* 5(5), 440–452.
- Chow, A. C. H. and Zeigler, B. P. (1994). Parallel DEVS: a parallel, hierarchical, modular modeling formalism. *Proceedings of the Winter Simulation Conference*, 716–722.
- Fujimoto, R. M. (2000). *Parallel and Distributed Simulation Systems*. Wiley.
- Kleinrock, L. (1975). *Queueing Systems, Volume I: Theory*. Wiley.
- Nicol, D. M. (1993). The cost of conservative synchronization in parallel discrete event simulations. *Journal of the ACM* 40(2), 304–333.
- Zeigler, B. P., Praehofer, H. and Kim, T. G. (2000). *Theory of Modeling and Simulation*, 2nd ed. Academic Press.

## 6. Open Questions

1. **Processes on several machines.** The windows and the exchange are written so that an exchange by messages between processes (MPI or sockets) can replace the one in memory; not yet done.
2. **Optimistic synchronisation** (Time Warp, Jefferson 1985) for models whose lookahead is small: snapshots make rollback possible, but it is not built.
3. **Partitioning.** Which partition gives the largest lookahead and the least imbalance is a graph partitioning problem: `calx/optimisation/partition.hpp`.
