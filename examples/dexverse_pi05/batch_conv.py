"""Worker side of server_batch.py: ExtPolicy's state/action conversion (eval_ext.py code, no model backend) in a
process pool, so the per-env wrist IK (numpy/scipy, ~10 ms per env and step) runs in parallel and unchanged."""
import os

import numpy as np

from eval_ext import ExtPolicy

CONV = None


def _expm_se3(m):
    """exp of a 4x4 se(3) twist matrix in closed form (Rodrigues); scipy's general expm otherwise."""
    if m[3].any() or not np.allclose(m[:3, :3], -m[:3, :3].T, atol=0):
        return _scipy_expm(m)
    k, v = m[:3, :3], m[:3, 3]
    th = float(np.sqrt(k[2, 1] ** 2 + k[0, 2] ** 2 + k[1, 0] ** 2))
    out = np.eye(4)
    if th < 1e-9:   # pure translation (prismatic joint) or ~zero rotation
        out[:3, :3] += k
        out[:3, 3] = v + 0.5 * k @ v
        return out
    k2 = k @ k
    s, c = np.sin(th), np.cos(th)
    out[:3, :3] += (s / th) * k + ((1 - c) / th ** 2) * k2
    out[:3, 3] = v + ((1 - c) / th ** 2) * (k @ v) + ((th - s) / th ** 3) * (k2 @ v)
    return out


def fast_wrist():
    """Use the closed-form twist exponential in dexverse_xlvla.wrist.Wrist.pose (opt-in, env BATCH_FAST_EXPM=1: same results to 1e-13 but not faster than scipy, 12/01)."""
    global _scipy_expm
    import dexverse_xlvla.wrist as W

    if os.environ.get("BATCH_FAST_EXPM", "0") == "1" and W.expm is not _expm_se3:
        _scipy_expm = W.expm
        W.expm = _expm_se3


class Converter(ExtPolicy):
    def __init__(self, cfg: dict):   # ExtPolicy.__init__ without the inference backend
        from dexverse_xlvla import hands as H
        from dexverse_xlvla.pi05.v3_dataset import PROMPTS
        from dexverse_xlvla.wrist import Wrist

        self.cfg, self.hand = cfg, cfg["hand"]
        self.prompt, self.replan = PROMPTS[cfg["task"]], int(cfg.get("replan", 10))
        self._setup(cfg, H, Wrist)


def init(cfg: dict):
    global CONV
    import torch

    torch.set_num_threads(1)
    fast_wrist()
    # The hand model (re)writes its URDF cache files while loading, so workers starting together can read another's
    # half-written file (xml ParseError, 12/02). The pool would respawn the worker anyway; retry here instead.
    import random
    import time
    from xml.etree.ElementTree import ParseError

    for attempt in range(8):
        try:
            CONV = Converter(cfg)
            return
        except ParseError:
            if attempt == 7:
                raise
            time.sleep(0.2 + random.random() * (attempt + 1))


def actions(rows):
    """[(chunk row, observed q), ...] -> [action, ...]"""
    return [CONV._action(np.asarray(o, np.float64), np.asarray(q, np.float64)) for o, q in rows]


def states(qs):
    return [CONV._state(np.asarray(q, np.float64)) for q in qs]


def pid():
    return os.getpid()
