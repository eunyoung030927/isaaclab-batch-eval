"""The batched closed-loop evaluation loop: many episodes as N parallel envs of one simulator process, one batched
policy call per replan step.

    results = run(env, policy, episodes, max_steps=3000, replan=10, refill=True, out_dir="out/eval")

`env` is an EnvAdapter (adapters.py), `policy` a PolicyLink (policy_link.py) to a policy server (policy_server.py).
Simulator-agnostic: this file needs numpy only.

Scheduling
- An episode ends on success, on a termination reported by the env, or after `max_steps` of its own steps.
- A finished env holds its last action (its slot keeps simulating but leaves the policy batch).
- refill=False ("waves"): the next N episodes start only when all N envs have finished (full env reset first).
- refill=True: a finished env is restored, alone, to the next pending episode at the next replan step. Restoring only
  on replan steps keeps every active env on the same chunk boundary, so each replan stays ONE batched call over all
  active envs; the cost is at most replan - 1 idle steps per episode.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def log(msg: str):
    print(f"[batch_eval] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def run(env, policy, episodes: list, *, max_steps: int, replan: int = 10, refill: bool = True,
        out_dir: str | Path | None = None, save_first_frames: bool = False, meta: dict | None = None,
        log_every: int = 100) -> list[dict]:
    """Evaluate `episodes` (specs understood by env.restore; repeats allowed) on env.num_envs slots.
    Returns one result dict per episode, in episode order; writes <out_dir>/metrics.json if out_dir is given."""
    n = env.num_envs
    out = Path(out_dir) if out_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    pending = list(enumerate(episodes))          # (run index, episode spec)
    active, succeeded = np.zeros(n, bool), np.zeros(n, bool)
    run_of, spec_of = np.full(n, -1), [None] * n
    start, restore_err = np.zeros(n, int), np.zeros(n)
    results, last = [], None
    t = phase = 0                                # global step; replan steps are t = phase (mod replan)
    clock = {"policy_s": 0.0, "sim_s": 0.0, "restore_s": 0.0, "observe_s": 0.0}
    t_all, refills, resets = time.time(), 0, 0

    while pending or active.any():
        fresh = []
        boundary = (t - phase) % replan == 0
        if pending and (not active.any() or (refill and boundary and not active.all())):
            s = time.time()
            if not active.any():                 # first start, or the next wave: everything idle
                env.reset_all()
                phase, boundary, resets = t, True, resets + 1
            free = np.flatnonzero(~active)[: len(pending)].tolist()
            take = [pending.pop(0) for _ in free]
            errs = env.restore(free, [spec for _, spec in take])
            policy.reset(free)
            for i, (r, spec), err in zip(free, take, errs if errs is not None else [float("nan")] * len(free)):
                active[i], succeeded[i] = True, False
                run_of[i], spec_of[i], start[i], restore_err[i] = r, spec, t, err
            refills += len(free) if resets and active.sum() > len(free) else 0
            fresh = free
            clock["restore_s"] += time.time() - s

        ids = np.flatnonzero(active)
        s = time.time()
        obs = env.observe(ids, images=boundary, refresh=bool(fresh))
        obs["replan"] = bool(boundary)           # the policy server starts new chunks for all of ids now
        clock["observe_s"] += time.time() - s
        if save_first_frames and fresh and out is not None and "images" in obs:
            for b, i in enumerate(ids):
                if i in fresh:
                    np.savez(out / f"first_run{run_of[i]:04d}_env{i:03d}.npz",
                             state=obs["state"][b], **{k: v[b] for k, v in obs["images"].items()})

        s = time.time()
        act = policy.act(ids, obs)
        clock["policy_s"] += time.time() - s
        if last is None:
            last = np.repeat(act[:1], n, axis=0)  # idle slots need some valid target from the start
        last[ids] = act

        s = time.time()
        success, ended = env.step(last)
        clock["sim_s"] += time.time() - s
        t += 1
        own = t - start
        newly = active & (success | ended | (own >= max_steps))
        succeeded |= active & success
        for i in np.flatnonzero(newly):
            results.append({"run": int(run_of[i]), "episode": env.label(spec_of[i]), "success": bool(succeeded[i]),
                            "steps": int(own[i]), "env": int(i), "start_step": int(start[i]),
                            "restore_error": None if np.isnan(restore_err[i]) else float(restore_err[i])})
        active &= ~newly
        if t % log_every == 0 or not (pending or active.any()):
            log(f"step {t}: active {int(active.sum())}/{n}, pending {len(pending)}, done {len(results)}, "
                f"success {sum(r['success'] for r in results)}, policy {clock['policy_s']:.0f} s, "
                f"sim {clock['sim_s']:.0f} s, wall {time.time() - t_all:.0f} s")

    results.sort(key=lambda r: r["run"])
    timing = {"mode": "refill" if refill else "waves", "num_envs": n, "episodes": len(results), "global_steps": t,
              "full_resets": resets, "refills": refills, "wall_s": round(time.time() - t_all, 1),
              **{k: round(v, 1) for k, v in clock.items()},
              "episode_steps": int(sum(r["steps"] for r in results))}
    timing["env_steps_per_s"] = round(timing["episode_steps"] / max(timing["wall_s"], 1e-9), 1)
    k = sum(r["success"] for r in results)
    log(f"done: success {k}/{len(results)}, wall {timing['wall_s']:.0f} s, {timing['env_steps_per_s']} env-steps/s")
    if out is not None:
        (out / "metrics.json").write_text(json.dumps(
            {"success_rate": k / max(len(results), 1), "num_episodes": len(results), **(meta or {}),
             "timing": timing, "episodes": results}, indent=2))
    return results
