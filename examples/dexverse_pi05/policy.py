"""PolicyAdapter for DexVerse + the xlvla pi0.5 model (LeRobot 0.4.4): the policy-process half of the example.

Three processes, because each needs its own python:
  Isaac Sim python    run_eval.py (EnvAdapter + batch_eval.runner)
  "side" python       batch_eval.policy_server + this adapter: state/action conversion (cross_dex dexverse_xlvla,
                      wrist IK) in a ParallelMap pool of 8 workers
  model venv python   serve_lerobot_batch.py (pi0.5, started here through eval_ext.Backend), one GPU forward per
                      replan step for all active envs, split into micro-batches of PI05_MAX_BATCH

config = the cell's server.json written by make_cell.py (model, hand, task, wrist calibration, replan, ...).
env: BATCH_CONVERT_PROCS (8), POLICY_GPU (CUDA_VISIBLE_DEVICES of the model server; default: same as the caller).
"""
from __future__ import annotations

import os
import time
from multiprocessing.connection import Client

import numpy as np

import batch_conv
from batch_eval.adapters import PolicyAdapter
from batch_eval.parallel import ParallelMap
from eval_ext import IMG, Backend


class XlvlaPi05(PolicyAdapter):
    def setup(self, config: dict):
        if config.get("bimanual"):
            raise SystemExit("this example covers one-arm (31-D) models")
        # build one converter first, alone: loading the hand model writes the URDF cache the workers then read
        self.conv = batch_conv.Converter(config)
        self.replan = self.conv.replan
        self.pool = ParallelMap(int(os.environ.get("BATCH_CONVERT_PROCS", "8")), batch_conv.init, (config,))
        bcfg = dict(config, backend=config["backend"] + "_batch")   # serve_lerobot_batch.py
        if os.environ.get("POLICY_GPU"):
            bcfg["serve_env"] = dict(config.get("serve_env", {}), CUDA_VISIBLE_DEVICES=os.environ["POLICY_GPU"])
        self.backend = Backend(bcfg)

    def to_policy_obs(self, states):
        return self.pool.map(batch_conv.states, list(states))

    def infer_batch(self, obs):
        b = self.backend
        while b.conn is None:   # the model loads in the background (minutes); connect on first use
            try:
                b.conn = Client(("127.0.0.1", b.port), authkey=b.key.encode())
                print(f"[policy] model server up after {time.time() - b.t0:.0f} s", flush=True)
            except ConnectionRefusedError:
                if b.proc.poll() is not None or time.time() - b.t0 > 1800:
                    raise RuntimeError(f"model server did not start (exit {b.proc.poll()})")
                time.sleep(2)
        xs = [{**{k: o[v] for k, v in IMG.items()}, "state": o["state"], "prompt": self.conv.prompt} for o in obs]
        b.conn.send(("infer_batch", xs))
        return np.asarray(b.conn.recv(), np.float64)

    def to_env_action(self, rows):
        return self.pool.map(batch_conv.actions, rows)

    def close(self):
        self.backend.close()
        self.pool.close()
