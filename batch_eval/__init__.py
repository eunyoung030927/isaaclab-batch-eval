"""Batched closed-loop policy evaluation for Isaac Lab (and other vectorized simulators).

runner.run          the loop (waves or refill)
adapters            EnvAdapter / PolicyAdapter: what you implement
policy_link         simulator side of the policy process connection
policy_server       policy side (queues, one batched model call per replan step)
parallel            order-preserving process pool with 1 BLAS thread per worker
isaaclab_utils      auto-reset, neighbour-env visibility, camera refresh, seeded per-env reset
compare             paired comparison of two evaluations
"""
