"""Dummy PolicyAdapters for the Lift example. Replace with your model: infer_batch gets one observation per active
env and must return action chunks (B, H, action_dim) in ONE call (that is where batching pays off)."""
import time

import numpy as np

from batch_eval.adapters import PolicyAdapter


class NoisyHold(PolicyAdapter):
    """Chunks of small random actions around zero (Franka joint-position offsets; gripper open), plus a fixed
    per-call delay that stands in for a model forward: try --num_envs 1 vs 16 to see the batching gain."""

    def setup(self, config):
        self.dim, self.replan = int(config["action_dim"]), int(config.get("replan", 10))
        self.rng = np.random.default_rng(0)
        self.fixed_s, self.per_sample_s = 0.05, 0.002   # ~ a small model: fixed cost per call + cost per sample

    def infer_batch(self, obs):
        time.sleep(self.fixed_s + self.per_sample_s * len(obs))
        chunks = 0.05 * self.rng.standard_normal((len(obs), self.replan, self.dim))
        chunks[..., -1] = 1.0   # binary gripper action: open
        return chunks.astype(np.float32)
