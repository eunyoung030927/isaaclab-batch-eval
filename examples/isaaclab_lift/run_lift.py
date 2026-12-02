#!/usr/bin/env python
"""Minimal Isaac Lab example: Isaac-Lift-Cube-Franka-v0, episodes = seeds, a dummy policy in its own process.

  ./isaaclab.sh -p examples/isaaclab_lift/run_lift.py --num_envs 16 --episodes 32 --max_steps 250 --refill --headless

Shows the whole wiring with nothing but stock Isaac Lab:
- EnvAdapter on a ManagerBasedRLEnv: auto-reset off (time_out/success terms removed), per-env seeded reset for an
  episode spec that is a seed, success evaluated out of band (here: cube lifted 10 cm above its start).
- PolicyAdapter (policies.py) in a separate python process; replace it with your model.
The dummy policy does not solve the task: expect ~0% success. The point is the loop, timing and metrics.json.
"""
import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="Isaac-Lift-Cube-Franka-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--episodes", type=int, default=32, help="seeds 0..episodes-1")
parser.add_argument("--max_steps", type=int, default=250)
parser.add_argument("--replan", type=int, default=10)
parser.add_argument("--refill", action="store_true")
parser.add_argument("--policy", default="policies:NoisyHold", help="module:Class in this folder")
parser.add_argument("--policy_python", default=sys.executable, help="python for the policy process")
parser.add_argument("--output_dir", default="runs/lift/eval")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path[:0] = [str(REPO)]

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from batch_eval import isaaclab_utils as U  # noqa: E402
from batch_eval.adapters import EnvAdapter  # noqa: E402
from batch_eval.policy_link import PolicyLink  # noqa: E402
from batch_eval.runner import log, run  # noqa: E402


class LiftEnv(EnvAdapter):
    def __init__(self, n):
        cfg = parse_env_cfg(args.task, device=args.device, num_envs=n)
        U.take_over_terminations(cfg, ("time_out",))   # keep object_dropping: it ends (and resets) an episode
        self.env = gym.make(args.task, cfg=cfg)
        self.base, self.num_envs = self.env.unwrapped, n
        self.start_z = np.zeros(n)

    def _object_z(self):
        obj = self.base.scene["object"]
        return (obj.data.root_pos_w[:, 2] - self.base.scene.env_origins[:, 2]).cpu().numpy()

    def reset_all(self):
        self.env.reset()

    def restore(self, env_ids, seeds):
        U.reset_envs_seeded(self.base, env_ids, seeds)   # this task's own randomized reset, one seed per env
        self.start_z[list(env_ids)] = self._object_z()[list(env_ids)]
        return None

    def observe(self, env_ids, images, refresh):
        q = self.base.scene["robot"].data.joint_pos[env_ids]
        return {"state": q.cpu().numpy().astype(np.float32)}   # no cameras in this task: state only

    def step(self, actions):
        _, _, terminated, truncated, _ = self.env.step(torch.from_numpy(actions).to(self.base.device))
        success = self._object_z() - self.start_z > 0.10
        return success, (terminated | truncated).cpu().numpy().reshape(-1)


def main():
    n = min(args.num_envs, args.episodes)
    env = LiftEnv(n)
    # Same python as Isaac (default): keep its PYTHONPATH (Isaac's python.sh puts numpy etc. there).
    # Another venv: drop Isaac's PYTHONPATH so its packages do not shadow the venv's.
    policy_env = dict(os.environ)
    keep = [policy_env.get("PYTHONPATH", "")] if args.policy_python == sys.executable else []
    policy_env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(HERE)] + [p for p in keep if p])
    cfg = Path(args.output_dir).parent / "policy.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(f'{{"action_dim": {env.env.action_space.shape[-1]}, "replan": {args.replan}}}')
    policy = PolicyLink([args.policy_python, "-m", "batch_eval.policy_server", "--adapter", args.policy,
                         "--config", str(cfg)], env=policy_env)
    try:
        log(f"env up: {args.task} N={n}, action dim {env.env.action_space.shape[-1]}")
        run(env, policy, list(range(args.episodes)), max_steps=args.max_steps, replan=args.replan,
            refill=args.refill, out_dir=args.output_dir, meta={"task": args.task}, log_every=50)
        policy.close()
    except BaseException:
        policy.kill()
        raise
    env.env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
