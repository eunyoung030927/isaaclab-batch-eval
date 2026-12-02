#!/usr/bin/env python
"""DexVerse example (Isaac side): one evaluation cell (task x hand) of a pi0.5 model, all episodes as parallel envs.

  python.sh run_eval.py --demos <Task>_<hand>_right.pkl --ckpt <cell dir with server.json> --output_dir <dir> \
      --episodes 0-49 --num_envs 50 --max_steps 3000 [--refill] --headless

Episode k = episode k of the demo pickle: its recorded initial scene state, active-object masks and task state are
restored into one env (DexVerse's own restore functions, applied per env so refill can restore one env while the
others keep running). Success = the task's success term, evaluated out of band. Cameras 480x640 RGB.
The policy process is batch_eval.policy_server with policy.XlvlaPi05, started under XLVLA_SIDE_PYTHON.
This is the code behind the 12/01-02 DexVerse numbers in the README (there as eval_batch.py, same logic).
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--demos", required=True)
parser.add_argument("--ckpt", required=True, help="cell folder with server.json (make_cell.py)")
parser.add_argument("--output_dir", required=True)
parser.add_argument("--episodes", default="0-49", help="ranges and lists of demo episodes, repeats allowed: 0-49,0-49")
parser.add_argument("--num_envs", type=int, default=50)
parser.add_argument("--max_steps", type=int, default=3000)
parser.add_argument("--refill", action="store_true", help="refill finished envs instead of waves")
parser.add_argument("--partitions", type=int, default=32, help="physx.gpu_max_num_partitions")
parser.add_argument("--env_spacing", type=float, default=16.0, help="m; must exceed the 10 m camera far clip")
parser.add_argument("--save_first_frames", action="store_true")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(rendering_mode="performance", device="cuda:0")
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path[:0] = [str(REPO)]

from batch_eval import isaaclab_utils as U  # noqa: E402
from batch_eval.adapters import EnvAdapter  # noqa: E402
from batch_eval.policy_link import PolicyLink  # noqa: E402
from batch_eval.runner import log, run  # noqa: E402

IMAGE_SIZE = (480, 640)
CAMERAS = ("third_person_camera", "wrist_camera", "right_wrist_camera", "left_wrist_camera")


def parse_episodes(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


class DexVerseEnv(EnvAdapter):
    def __init__(self, payload: dict, n: int):
        import gymnasium as gym

        import dexverse.tasks  # noqa: F401
        from dexverse.replay_rigid_object import configure_replay_rigid_objects
        from dexverse.tasks.utils import parse_env_cfg
        from dexverse.teleop_utils.debug_visualization import configure_v1_debug_visualization
        from dexverse.teleop_utils.replay_teleop import (recorded_wrist_camera_body_collision,
                                                         set_wrist_camera_body_collision)

        self.demos, self.num_envs = payload["episodes"], n
        task, robot_type = payload["env_name"], payload["robot_type"]
        cfg = parse_env_cfg(task, device=args.device, num_envs=n, json_path=payload.get("json_path"))
        cfg = type(cfg)(robot_type=robot_type, enable_debug_vis=True)
        cfg.sim.device, cfg.scene.num_envs, cfg.scene.env_spacing = args.device, n, args.env_spacing
        if str(args.device).startswith("cuda"):
            cfg.sim.physx.gpu_max_num_partitions = args.partitions
        configure_v1_debug_visualization(cfg, cues_in_rgb=True)
        cfg.seed = payload["seed"]
        set_wrist_camera_body_collision(cfg, recorded_wrist_camera_body_collision(payload, robot_type))
        for name in CAMERAS:
            cam = getattr(cfg.scene, name, None)
            if cam is not None:
                cam.height, cam.width = IMAGE_SIZE
                cam.data_types = ["rgb"]
        for group in ("depth", "pointcloud"):
            if getattr(cfg.observations, group, None) is not None:
                setattr(cfg.observations, group, None)
        cfg.recorders = {}
        cfg.observations.policy.concatenate_terms = False
        removed = U.take_over_terminations(cfg, ("time_out", "success"))   # as the one-env evaluator: no auto-reset
        configure_replay_rigid_objects(cfg.scene)
        self.cams = [c for c in CAMERAS if getattr(cfg.scene, c, None) is not None]
        U.check_camera_spacing(cfg, self.cams)
        U.floor_per_env(n, log=log)
        self.env = gym.make(task, cfg=cfg, render_mode=None)
        self.base = self.env.unwrapped
        self.success = U.TermProbe(removed["success"])
        wrist = next(c for c in self.cams if c != "third_person_camera")
        self.keys = {"observation.images.third_person": "third_person_camera", "observation.images.eye_in_hand": wrist}
        robot = self.base.scene["robot"]
        ids = []   # joint order of the training data (LeRobotSpoolRecorder): action-term joints first
        for name in self.base.action_manager.active_terms:
            term = self.base.action_manager.get_term(name)
            j = term._joint_ids
            j = list(range(robot.num_joints))[j] if isinstance(j, slice) else list(j)
            ids += [int(i) for i in j[: int(term.action_dim)]]
        self.order = ids + [i for i in range(robot.num_joints) if i not in set(ids)]

    def reset_all(self):
        self.env.reset()

    def restore(self, env_ids, episodes):
        import torch

        sys.path.insert(0, f"{os.environ['DEXVERSE_ROOT']}/scripts/demo_tools")
        from _active_object_masks import apply_recorded_active_masks

        from dexverse.scene_state import clear_joint_velocity_targets
        from dexverse.teleop_utils.episode_task_state import (reset_managers_after_state_restore,
                                                              restore_episode_task_state)
        from dexverse.teleop_utils.replay_teleop import _to_torch

        def cat(trees):
            if isinstance(trees[0], dict):
                return {k: cat([t[k] for t in trees]) for k in trees[0]}
            return torch.cat([t.reshape(1, *t.shape[1:]) if t.ndim and t.shape[0] == 1 else t[None] for t in trees], 0)

        eps = [self.demos[e] for e in episodes]
        with torch.inference_mode():
            states = [_to_torch(ep["initial_state"], self.base.device) for ep in eps]
            ids = torch.tensor([int(i) for i in env_ids], dtype=torch.int64, device=self.base.device)
            self.base.reset_to(cat(states), ids, is_relative=True)   # touches only these envs
            clear_joint_velocity_targets(self.base.scene, ids)
            for j, ep in enumerate(eps):
                apply_recorded_active_masks(self.base, ep, ids[j:j + 1])
                skipped = restore_episode_task_state(self.base, ep.get("task_state"), env_index=int(env_ids[j]),
                                                     legacy_goal_pose=ep.get("goal_pose"))
                if skipped:
                    raise RuntimeError(f"env {env_ids[j]}: task state not restored: {skipped}")
            reset_managers_after_state_restore(self.base, env_ids=ids)
            live = self.base.scene.get_state(is_relative=True)

        def largest(rec, now, i):   # restore check: recorded vs live state of env i
            if isinstance(rec, dict):
                return max((largest(rec[k], now[k], i) for k in rec), default=0.0)
            if not rec.numel():
                return 0.0
            return float((rec.float().reshape(now[i:i + 1].shape) - now[i:i + 1].float()).abs().max())

        return [largest(s, live, int(env_ids[j])) for j, s in enumerate(states)]

    def observe(self, env_ids, images, refresh):
        import numpy as np

        if refresh:
            U.refresh_cameras(self.base, self.cams)
        q = self.base.scene["robot"].data.joint_pos[:, self.order][env_ids]
        obs = {"state": q.cpu().numpy().astype(np.float32)}
        if images:
            obs["images"] = {k: self.base.scene[c].data.output["rgb"][env_ids, ..., :3].cpu().numpy()
                             for k, c in self.keys.items()}
        return obs

    def step(self, actions):
        import torch

        _, _, terminated, truncated, _ = self.env.step(torch.from_numpy(actions).to(self.base.device))
        return self.success(self.base), (terminated | truncated).cpu().numpy().reshape(-1)


def main():
    payload = pickle.load(open(args.demos, "rb"))
    episodes = parse_episodes(args.episodes)
    n = min(args.num_envs, len(episodes))
    side = {k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "PYTHONPATH", "CONDA_PREFIX")}
    side["PYTHONPATH"] = os.pathsep.join([str(REPO), str(HERE), os.environ.get("XLVLA_SIDE_PATH", "")])
    policy = PolicyLink([os.environ["XLVLA_SIDE_PYTHON"], "-m", "batch_eval.policy_server", "--adapter",
                         "policy:XlvlaPi05", "--config", str(Path(args.ckpt) / "server.json")], env=side)
    try:
        env = DexVerseEnv(payload, n)
        log(f"env up: N={n} device={env.base.device} cameras={env.cams}")
        replan = int(json.loads((Path(args.ckpt) / "server.json").read_text()).get("replan", 10))  # = adapter's
        run(env, policy, episodes, max_steps=args.max_steps, replan=replan, refill=args.refill,
            out_dir=args.output_dir, save_first_frames=args.save_first_frames,
            meta={"task": payload["env_name"], "robot_type": payload["robot_type"], "demos": args.demos,
                  "image_size": IMAGE_SIZE, "device": args.device})
        policy.close()
        env.env.close()
    except BaseException:
        policy.kill()   # else the model server keeps its GPU memory
        raise


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        print("[batch_eval] FAILED", flush=True)
        sys.stdout.flush()
        os._exit(1)
    finally:
        simulation_app.close()
