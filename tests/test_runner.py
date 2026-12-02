"""Scheduler test without Isaac: a fake env whose episodes have different lengths.

  python tests/test_runner.py      (or: pytest tests)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch_eval.adapters import EnvAdapter  # noqa: E402
from batch_eval.runner import run  # noqa: E402


class FakeEnv(EnvAdapter):
    """Episode e succeeds after 5 + 7 * (e % 3) steps; restore must only ever touch the given envs."""

    def __init__(self, n=4):
        self.num_envs = n
        self.length, self.t = np.zeros(n, int), np.zeros(n, int)
        self.restores = []

    def reset_all(self):
        pass

    def restore(self, env_ids, episodes):
        assert len(env_ids) > 0, "restore called with no envs"
        self.restores.append(list(env_ids))
        for i, e in zip(env_ids, episodes):
            self.length[i], self.t[i] = 5 + 7 * (e % 3), 0
        return [0.0] * len(env_ids)

    def observe(self, env_ids, images, refresh):
        return {"state": np.zeros((len(env_ids), 2), np.float32)}

    def step(self, actions):
        self.t += 1
        return self.t >= self.length, np.zeros(self.num_envs, bool)


class FakePolicy:
    def reset(self, env_ids):
        pass

    def act(self, env_ids, obs):
        return np.zeros((len(env_ids), 3), np.float32)


def _run(refill):
    env = FakeEnv()
    res = run(env, FakePolicy(), list(range(10)), max_steps=30, replan=4, refill=refill, log_every=10**9)
    return env, res


def test_same_results_both_modes():
    for refill in (True, False):
        _, res = _run(refill)
        assert [r["run"] for r in res] == list(range(10))
        assert all(r["success"] for r in res)
        assert [r["steps"] for r in res] == [5 + 7 * (e % 3) for e in range(10)]


def test_refill_is_faster_with_uneven_episodes():
    _, waves = _run(False)
    _, refill = _run(True)
    end = lambda res: max(r["start_step"] + r["steps"] for r in res)  # noqa: E731
    assert end(refill) < end(waves)
    # refills start only on replan boundaries (all envs keep one shared chunk phase)
    assert all(r["start_step"] % 4 == 0 for r in refill)


if __name__ == "__main__":
    test_same_results_both_modes()
    test_refill_is_faster_with_uneven_episodes()
    print("ok")
