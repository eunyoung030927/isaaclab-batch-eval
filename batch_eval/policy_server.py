"""Policy side: one action queue per env, one batched model call per replan step.

    python -m batch_eval.policy_server --adapter my_pkg.my_policy:MyPolicy --config cfg.json --port P --authkey K
(PolicyLink adds --port/--authkey and starts this for you.)

Protocol (from PolicyLink):
  ("reset", [env ids])                         -> "ok"     clear those envs' queues only
  ("act", {"ids", "state": (B, ...), "replan": bool, ["images": {name: (B, H, W, 3)}]})
                                               -> (B, action_dim) float32 bytes
  ("close", None)                              -> exit
On a replan "act" every listed env must have an empty queue; the server converts the
states (adapter.to_policy_obs), calls adapter.infer_batch ONCE for all of them, and keeps the first `replan` actions
of each chunk. Every "act" then pops one action per env and converts it (adapter.to_env_action).
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from multiprocessing.connection import Listener

import numpy as np


def serve(adapter, port: int, authkey: str, log_every: int = 50):
    queues: dict[int, list] = {}
    stats = {"replans": 0, "infer_s": 0.0, "convert_s": 0.0, "acts": 0, "max_batch": 0}
    with Listener(("127.0.0.1", port), authkey=authkey.encode()) as listener, listener.accept() as conn:
        while True:
            kind, msg = conn.recv()
            if kind == "close":
                print(f"[policy_server] {json.dumps(stats)}", flush=True)
                adapter.close()
                return
            if kind == "reset":
                queues.update({int(i): [] for i in msg})
                conn.send("ok")
                continue
            ids, state = msg["ids"], np.asarray(msg["state"])
            if msg.get("replan", "images" in msg):
                t0 = time.time()
                busy = [i for i in ids if queues.get(i)]
                if busy:
                    raise RuntimeError(f"replan while envs {busy[:5]} still have queued actions "
                                       "(the simulator side must replan every `replan` steps)")
                pobs = adapter.to_policy_obs(state)
                obs = [{"state": pobs[b], **{k: v[b] for k, v in msg.get("images", {}).items()}} for b in range(len(ids))]
                chunks = np.asarray(adapter.infer_batch(obs))
                for b, i in enumerate(ids):
                    queues[i] = list(chunks[b][: adapter.replan])
                stats["replans"] += 1
                stats["max_batch"] = max(stats["max_batch"], len(ids))
                stats["infer_s"] += time.time() - t0
                if stats["replans"] % log_every == 0:
                    print(f"[policy_server] replan {stats['replans']}: batch {len(ids)}, "
                          f"{1000 * (time.time() - t0):.0f} ms", flush=True)
            t0 = time.time()
            rows = [(queues[i].pop(0), state[b]) for b, i in enumerate(ids)]
            acts = adapter.to_env_action(rows)
            stats["convert_s"] += time.time() - t0
            stats["acts"] += 1
            conn.send(np.asarray(acts, np.float32).tobytes())


def load_adapter(spec: str):
    mod, _, name = spec.partition(":")
    return getattr(importlib.import_module(mod), name)()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter", required=True, help="module:Class of a PolicyAdapter")
    ap.add_argument("--config", default=None, help="json file passed to adapter.setup")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--authkey", required=True)
    a = ap.parse_args()
    adapter = load_adapter(a.adapter)
    adapter.setup(json.load(open(a.config)) if a.config else {})
    serve(adapter, a.port, a.authkey)


if __name__ == "__main__":
    main()
