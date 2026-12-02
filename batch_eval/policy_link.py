"""Simulator side of the policy connection: starts the policy server (policy_server.py) as its own process group and
talks to it over multiprocessing.connection (localhost, random port, random auth key).

    policy = PolicyLink([python, "-m", "batch_eval.policy_server", "--adapter", "pkg.mod:MyPolicy", "--config", cfg])
    policy.reset([0, 1, 2]); actions = policy.act(ids, obs); policy.close()

The server is a separate process so the model can use a different python / venv than the simulator (Isaac Sim ships
its own python), and so a crash on either side does not leave the other holding GPU memory: kill() takes down the
whole process group (the server and anything it started, e.g. a model server).
"""
from __future__ import annotations

import os
import secrets
import signal
import socket
import subprocess
import time
from multiprocessing.connection import Client

import numpy as np


class PolicyLink:
    def __init__(self, cmd: list[str], env: dict | None = None, connect_timeout: float = 300.0):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        key = secrets.token_hex(16)
        self.proc = subprocess.Popen(list(cmd) + ["--port", str(port), "--authkey", key], env=env,
                                     start_new_session=True)
        t0 = time.time()
        while True:
            try:
                self.conn = Client(("127.0.0.1", port), authkey=key.encode())
                return
            except ConnectionRefusedError:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"policy server exited ({self.proc.returncode})")
                if time.time() - t0 > connect_timeout:
                    self.kill()
                    raise RuntimeError("policy server did not open its port")
                time.sleep(1)

    def reset(self, env_ids) -> None:
        """These envs start a new episode: drop their queued actions."""
        self.conn.send(("reset", [int(i) for i in env_ids]))
        self.conn.recv()

    def act(self, env_ids: np.ndarray, obs: dict) -> np.ndarray:
        self.conn.send(("act", {"ids": [int(i) for i in env_ids], **obs}))
        return np.frombuffer(self.conn.recv(), dtype=np.float32).reshape(len(env_ids), -1)

    def close(self, timeout: float = 120.0) -> None:
        try:
            self.conn.send(("close", None))
            self.proc.wait(timeout=timeout)
        except Exception:
            self.kill()

    def kill(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass
