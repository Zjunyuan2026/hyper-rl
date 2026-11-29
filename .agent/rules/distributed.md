---
name: distributed
description: Distributed correctness for HyperRL callers
paths:
  - hyper_rl/workers/**
  - hyper_rl/weight_sync/**
  - hyper_rl/trainer/**
  - hyper_rl/async_runtime/**
---

# Distributed Correctness

- Preserve collective order and process-group membership across ranks; padding ranks must participate consistently.
- Wait for asynchronous communication before consuming tensors. Synchronize cross-stream access with events.
- Distinguish autograd-aware collectives from parameter publication outside autograd.
- Read the pinned HyperParallel API signatures before calling wrappers; raw process groups and group-info objects differ.
- Preserve parameter identity across sharding, optimizer binding, offload and weight publication.
- Use HyperParallel lifecycle interfaces. Do not free its internal storage or mutate its communication caches speculatively.
- Preserve rollout sleep/wake and training/offload ordering; publication failures propagate.
- Validate changes to Hyper internals in its own repository, then update the exact wheel and provenance here.
