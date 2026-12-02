"""Isaac-side policy for the common DexVerse evaluator (eval_lerobot.py via run_eval_ext.py / server_ext.py) that serves
the B200-trained xlvla-representation models (2026-11-27): LeRobot pi0.5 and GR00T N1.7, one arm (31-D) and two arms (62-D).

The DexVerse <-> policy-space conversion is the cross_dex one used for the xlvla pi0.5 "pi05_joint" runs
(dexverse_xlvla/pi05/eval_policy.py and eval_bimanual.py, HyeonseokE/cross_dex 828dc23), with the hand models built
directly (no latent checkpoint is needed in joint space):
  state  : evaluator joint_pos -> [canonical wrist 9 (xyz + rot6d) | fingers normalized to [-1, 1], zero-padded to 22]
           (two arms: [R 31 | L 31], dexverse_xlvla.bimanual "joint" space)
  actions: chunk from the inference process, the first `replan` executed open loop; wrist 9 -> wrist joints by IK
           (warm start = observed wrist joints), fingers -> joint angles with the hand's limits.
Mounting-face wrist (Dexverse-CSI/pi05-cross-dex-hand-mount-single-20k): "mount_offset" = o, the old-minus-new origin in
the wrist frame (constant per hand, fitted from the training data); state pos -= R o, action pos += R o, R = [c0 c1 c0xc1].

The model runs in its own venv (serve_lerobot.py / serve_groot.py next to this file), started here and reached over
multiprocessing.connection, protocol of cross_dex pi05/serve.py:
  ("infer", {"image", "wrist_image"[, "left_wrist_image"]: HWC uint8, "state": (D,), "prompt": str}) -> (H, D) float32
server.json keys: backend (lerobot | groot), python, policy_ckpt, hand, task, wrist (wrist_calib_<task>.json),
  names_json (action joint names per <Task>_<hand>), bimanual, replan (10), mount_offset, serve_args, serve_env, log_dir.
Per-episode timing (steps, wall s, inference s) is appended to <log_dir>/timing.jsonl.
"""
from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import time
from multiprocessing.connection import Client

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = {"image": "observation.images.third_person", "wrist_image": "observation.images.eye_in_hand"}
IMG2 = dict(IMG, left_wrist_image="observation.images.eye_in_hand_left")
DROP_ENV = ("PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONHOME", "CONDA_PREFIX", "CARB_APP_PATH", "ISAAC_PATH",
            "EXP_PATH", "RESOURCE_NAME")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _frame(v: np.ndarray) -> np.ndarray:
    """rot6d (c0, c1) of a 9-D wrist vector -> orthonormal R = [c0 c1 c0 x c1] (Gram-Schmidt)"""
    c0 = v[3:6] / np.linalg.norm(v[3:6])
    c1 = v[6:9] - c0 * float(c0 @ v[6:9])
    c1 = c1 / np.linalg.norm(c1)
    return np.stack([c0, c1, np.cross(c0, c1)], -1)


class Backend:
    def __init__(self, cfg: dict):
        self.port, self.key = _free_port(), secrets.token_hex(8)
        env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
        env.update({k: str(v) for k, v in cfg.get("serve_env", {}).items()})
        cmd = [cfg["python"], os.path.join(HERE, f"serve_{cfg['backend']}.py"), "--ckpt", cfg["policy_ckpt"],
               "--port", str(self.port), "--authkey", self.key] + [str(a) for a in cfg.get("serve_args", [])]
        self.proc = subprocess.Popen(cmd, env=env, cwd=HERE)
        self.conn, self.t0 = None, time.time()

    def infer(self, x: dict) -> np.ndarray:
        while self.conn is None:   # lazy: model load can take minutes; the evaluator only waits for server.py
            try:
                self.conn = Client(("127.0.0.1", self.port), authkey=self.key.encode())
                print(f"[ext] inference server up after {time.time() - self.t0:.0f} s", flush=True)
            except ConnectionRefusedError:
                if self.proc.poll() is not None or time.time() - self.t0 > 1800:
                    raise RuntimeError(f"inference server did not start (exit {self.proc.poll()})")
                time.sleep(2)
        self.conn.send(("infer", x))
        return np.asarray(self.conn.recv(), np.float64)

    def close(self):
        try:
            if self.conn is not None:
                self.conn.send(("close", None))
            self.proc.wait(timeout=60)
        except (OSError, EOFError, subprocess.TimeoutExpired):
            self.proc.kill()


class ExtPolicy:
    bimanual = False

    def __init__(self, cfg: dict):
        from dexverse_xlvla import hands as H
        from dexverse_xlvla.pi05.v3_dataset import PROMPTS
        from dexverse_xlvla.wrist import Wrist

        self.cfg, self.hand = cfg, cfg["hand"]
        self.prompt, self.replan = PROMPTS[cfg["task"]], int(cfg.get("replan", 10))
        self._setup(cfg, H, Wrist)
        self.backend = Backend(cfg)
        self.queue, self.ep, self.timing = [], -1, None

    def _setup(self, cfg, H, Wrist):
        short = cfg["task"].removeprefix("Dexverse-").rsplit("-", 1)[0]
        self.names = json.load(open(cfg["names_json"]))[f"{short}_{self.hand}"]["action"]
        self.m = H.CanonicalHandModel(self.hand)
        self.idx = self.m.data_index(self.names)
        self.wrist = Wrist(json.load(open(cfg["wrist"]))[self.hand], self.m.canon.numpy())
        self.off = np.asarray(cfg["mount_offset"], np.float64) if cfg.get("mount_offset") else None
        self.pad = int(cfg.get("pad", 22))

    # ---- timing ----
    def _flush(self):
        if self.timing and self.timing["steps"] and self.cfg.get("log_dir"):
            os.makedirs(self.cfg["log_dir"], exist_ok=True)
            t = dict(self.timing, wall_s=round(time.time() - self.timing.pop("t_start"), 2), episode=self.ep)
            with open(os.path.join(self.cfg["log_dir"], "timing.jsonl"), "a") as f:
                f.write(json.dumps(t) + "\n")

    def reset(self):
        self._flush()
        self.queue, self.ep = [], self.ep + 1
        self.timing = {"t_start": time.time(), "steps": 0, "chunks": 0, "infer_s": 0.0}

    # ---- conversion ----
    def _state(self, q: np.ndarray) -> np.ndarray:
        wrist = self.wrist.vec_from_joints(q[None, :6])[0]
        if self.off is not None:
            wrist[:3] -= _frame(wrist) @ self.off
        fingers = self.m.angles_to_normalized(torch.tensor(q[None, : len(self.names)][:, self.idx],
                                                           dtype=torch.float32)).clamp(-1, 1)[0].numpy()
        f = np.zeros(self.pad, np.float32)
        f[: len(fingers)] = fingers
        return np.concatenate([wrist, f]).astype(np.float32)

    def _action(self, out: np.ndarray, q: np.ndarray) -> np.ndarray:
        v = out[:9].copy()
        if self.off is not None:
            v[:3] += _frame(v) @ self.off
        act = np.zeros(len(self.names))
        act[:6] = self.wrist.actions_from_vec(v[None], q_init=q[:6])[0]
        qn = torch.tensor(out[9:9 + len(self.idx)], dtype=torch.float32).clamp(-1, 1)
        lo, hi = self.m._lower, self.m._upper
        act[self.idx] = ((qn + 1) * 0.5 * (hi - lo) + lo).numpy()
        return act

    def act(self, message: dict) -> np.ndarray:
        obs = {k: np.frombuffer(d, dtype=t).reshape(s).copy() for k, (s, t, d) in message.items()}
        q = obs["observation.state"].astype(np.float64)
        if not self.queue:
            x = {k: obs[v].astype(np.uint8) for k, v in (IMG2 if self.bimanual else IMG).items()}
            x.update(state=self._state(q), prompt=self.prompt)
            t0 = time.time()
            self.queue = list(self.backend.infer(x)[: self.replan])
            self.timing["infer_s"] += time.time() - t0
            self.timing["chunks"] += 1
        self.timing["steps"] += 1
        return self._action(np.asarray(self.queue.pop(0), np.float64), q).astype(np.float32)

    def close(self):
        self._flush()
        self.timing = None
        self.backend.close()


class ExtBimanualPolicy(ExtPolicy):
    bimanual = True

    def _setup(self, cfg, H, Wrist):
        from dexverse_xlvla import bimanual as B

        if cfg.get("mount_offset"):
            raise ValueError("bimanual: mounting-face wrist not supported")
        self.space = B.build(cfg["wrist"], self.hand, "joint", None, None, int(cfg.get("pad", B.PAD)))
        self.sides = B.SIDES

    def _state(self, q):
        return self.space.to_policy(q[None, : self.space.n_act], "state")[0].astype(np.float32)

    def _action(self, out, q):
        q0 = {s: q[self.space.side[s]["wdims"]] for s in self.sides}   # observed wrist joints (state = action order)
        return self.space.to_action(out[None, : self.space.dim], q0)[0]
