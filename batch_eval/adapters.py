"""The two things you implement to evaluate your task and your model with batch_eval.

EnvAdapter  — lives in the simulator process (e.g. Isaac Lab's python.sh), wraps ONE env with num_envs parallel envs.
PolicyAdapter — lives in the policy process (any python: the one with your model's dependencies), see policy_server.py.

Data that crosses the process boundary is plain numpy (pickled by multiprocessing.connection):
  observation for the active envs ids (B of them):
    {"state": (B, ...) float32, "images": {name: (B, H, W, 3) uint8}}   ("images" only on replan steps; the runner
    adds "replan": True/False)
  actions back: (B, action_dim) float32, row b for env ids[b].
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class EnvAdapter:
    """Simulator side. All methods take/return numpy; env ids are slot indices 0..num_envs-1."""

    num_envs: int

    def reset_all(self) -> None:
        """Full reset of every env (called before the first episodes and before each wave)."""
        raise NotImplementedError

    def restore(self, env_ids: Sequence[int], episodes: Sequence[Any]) -> Sequence[float] | None:
        """Put episode episodes[j] into env env_ids[j], WITHOUT touching any other env (refill calls this while the
        others are mid-episode). An episode spec is whatever you put in the episode list: a recorded initial state,
        a seed, an index into your demo file... Return a per-episode restore error (or None)."""
        raise NotImplementedError

    def observe(self, env_ids: np.ndarray, images: bool, refresh: bool) -> dict:
        """Observation of env_ids. images=True on replan steps. refresh=True right after a restore: re-render the
        cameras first, otherwise the restored envs still show the frame from before the restore."""
        raise NotImplementedError

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Step ALL envs with actions (num_envs, action_dim). Return (success, ended), each bool (num_envs,).
        `ended` = any other episode end your task defines (not success, not the step limit: the runner counts steps).
        Make sure the env does not auto-reset on its own (Isaac Lab does by default; see isaaclab_utils)."""
        raise NotImplementedError

    def label(self, episode: Any):
        """How an episode spec is written into metrics.json (must be JSON serializable)."""
        return episode


class PolicyAdapter:
    """Policy side. One instance per evaluation; see policy_server.serve for the call order."""

    replan: int = 10   # actions executed from each predicted chunk before the next model call

    def setup(self, config: dict) -> None:
        """Load the model (or start your model server), start worker pools. config = the --config json."""

    def to_policy_obs(self, states: np.ndarray) -> list:
        """Env state rows (B, ...) -> model state inputs, one per env. Default: unchanged."""
        return list(states)

    def infer_batch(self, obs: list[dict]) -> np.ndarray:
        """obs[b] = {"state": to_policy_obs row, <image name>: (H, W, 3) uint8, ...} -> chunks (B, H, D).
        This is THE batched model call; split it into micro-batches here if the whole batch does not fit in memory."""
        raise NotImplementedError

    def to_env_action(self, rows: list[tuple[np.ndarray, np.ndarray]]) -> list:
        """[(chunk row (D,), current env state row), ...] -> env actions, one per env. Default: the chunk row."""
        return [a for a, _ in rows]

    def close(self) -> None:
        pass
