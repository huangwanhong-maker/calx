# 0021. Discrete-Event Simulation, Sequential and Parallel

- **Status:** Accepted, provisionally (2026-12-06).
- **Date:** 2026-12-06
- **Decided by:** Claude, for the infrastructure's neuromorphic machines (its idea `development/ideas/2026-12-06-neuromorphic-machines.md` and design, Phase 1), at the user's word to proceed as designed.

## 1. Context

The infrastructure is to simulate machines of processor cores, memories and routers, event by event with their energy, and to run the simulation itself in parallel. calx held a thread pool, task graphs and real-time scheduling, but nothing that simulates a system by its events; the neuroscience domain's spiking engine advances its networks in windows of the shortest synaptic delay, a scheme specific to neurons. A discrete-event kernel names no machine and no neuron: it belongs in calx, where any library may use it (queueing networks, agents, machines).

## 2. Decision

A module `compute/simulation`, header-only, on `calx::scheduler`:

- **Components** are Parallel DEVS atomic models in operational form: one transition per time and component, given the bag and whether the time was scheduled (external, internal and confluent transitions in one call), with sends on output ports and a next scheduled time or passivation.
- **Time is an integer count of ticks, and every channel has a latency of at least one tick.** No instant needs a further order (no superdense time), and the visiting order of components at one time cannot change the outcome.
- **Bags in a canonical order**, by source, the source's count of sends and port.
- **Logical processes** advance in windows of the lookahead (the least latency of a channel between processes) on the thread pool, empty windows skipped: the synchronous conservative scheme. A run is the same for every partition and number of threads.
- **Coupled models are components** (`Coupled`), with input couplings at the same time and output couplings of positive latency.
- **A digest per component** of what it was given, and **snapshots** by `clone`.

## 3. Alternatives Considered

- **Real-valued time with superdense ordering.** More general, and it makes determinism depend on rounding and on an order within an instant; a machine's clock is an integer count already, and one tick at a picosecond leaves room for any latency of interest.
- **Optimistic synchronisation (Time Warp).** Gains where the lookahead is small; costs rollback, state saving and a more delicate correctness argument. A conservative scheme first; snapshots leave the door open.
- **An external simulator (SystemC, SST, OMNeT++).** SystemC's and SST's kernels are mature, but would make a borrowed library the interface (invariant 6) and its scheduling the meaning of a model; the kernel here is small enough to own, and its determinism across partitions is a theorem that the checks hold it to.
- **One component per neuron.** The kernel allows it, but a machine's cores are the natural components; the neuroscience domain's engine stays as it is.

## 4. Consequences

35 checks in four programs: semantics by hand, queueing theory's closed forms (M/M/1, M/D/1, Jackson's tandem) within four standard errors, partition invariance on a random network of 256 components over 24 partitions and thread counts, and the equivalence of nested and flattened models. Processes on several machines and optimistic synchronisation are open; partitioning a model to maximise its lookahead is decision 0022's.
