"""Isaac Lab helpers for batched evaluation (import inside the Isaac Sim process, after AppLauncher).

The three things that silently break a batched evaluation in Isaac Lab:
1. Auto-reset: ManagerBasedRLEnv resets an env as soon as a termination term fires (time_out, success, ...), so the
   env is already back at its default start when you look at it. -> take_over_terminations()
2. Cameras see the other envs: the default env_spacing (often 2-3 m) is far smaller than a camera's far clip (DexVerse
   third-person camera: 10 m). Neighbouring tables/robots appear in the image, and a ground plane spawned once at the
   origin is missing under far-away envs. Policies trained on single-env renders fail systematically (12/01: 71% -> 53%
   on 6 cells). -> spacing > far clip (check_camera_spacing) + floor_per_env
3. Stale images after a restore: cameras keep the last render until the next render. -> refresh_cameras
"""
from __future__ import annotations

import inspect


def take_over_terminations(env_cfg, names: tuple[str, ...] | None = None):
    """Remove termination terms from the env config so Isaac Lab does not auto-reset on them: `names` (e.g.
    ("time_out", "success")), or every term if None. Returns {name: term cfg} of the removed terms; evaluate the ones
    you need with TermProbe and end episodes yourself (the batch_eval runner does the step limit). Terms you keep
    still end (and auto-reset) an env; report them as `ended` from EnvAdapter.step."""
    removed = {}
    terms = env_cfg.terminations
    for name in list(vars(terms)):
        cfg = getattr(terms, name)
        if cfg is None or name.startswith("_") or not hasattr(cfg, "func") or (names is not None and name not in names):
            continue
        removed[name] = cfg
        setattr(terms, name, None)
    return removed


class TermProbe:
    """Evaluate a (removed) termination/reward term for all envs, out of band: probe(env) -> bool numpy (num_envs,).
    Works for function terms and class terms (ManagerTermBase subclasses)."""

    def __init__(self, cfg):
        self.cfg, self.fn = cfg, None if inspect.isclass(cfg.func) else cfg.func

    def __call__(self, env):
        import torch

        if self.fn is None:
            self.fn = self.cfg.func(cfg=self.cfg, env=env)
        v = self.fn(env, **(self.cfg.params or {}))
        return torch.as_tensor(v).reshape(-1).bool().cpu().numpy()


def camera_far_clips(env_cfg, names) -> dict:
    out = {}
    for name in names:
        cam = getattr(env_cfg.scene, name, None)
        rng = getattr(getattr(cam, "spawn", None), "clipping_range", None)
        if rng is not None:
            out[name] = float(rng[1])
    return out


def check_camera_spacing(env_cfg, names, scene_extent: float = 2.0):
    """Raise if a camera can see the next env: env_spacing must exceed far clip + the scene's own extent."""
    clips = camera_far_clips(env_cfg, names)
    need = max(clips.values(), default=0.0) + scene_extent
    if env_cfg.scene.env_spacing < need:
        raise ValueError(f"env_spacing {env_cfg.scene.env_spacing} m < camera far clip {clips} + scene extent "
                         f"{scene_extent} m: neighbouring envs will be in the images; set env_spacing >= {need:.0f}")


def floor_per_env(num_envs: int, ground: str = "/World/GroundPlane", visual_child: str = "FloorVisual",
                  hide_child: str = "Environment", log=print):
    """Patch SimulationContext.reset so that, before the first reset, the ground prim `ground` (spawned once at the
    origin) is copied under every /World/envs/env_i as a VISUAL copy (collision prims deactivated), and the original's
    visible mesh (child named `hide_child`) is hidden. The original's collision plane (infinite) stays global, exactly
    as with one env. Call before gym.make. (spawn_ground_plane cannot take an env regex path, and a prim spawned under
    env_0 after cloning is not copied to the other envs; this is why it copies specs directly.)"""
    from isaaclab.sim import SimulationContext
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    reset = SimulationContext.reset

    def patched(self, *a, **k):
        if not getattr(self, "_floor_per_env_done", False):
            self._floor_per_env_done = True
            stage = self.stage
            src = stage.GetPrimAtPath(ground)
            if src.IsValid():
                for layer in [s for s in stage.GetLayerStack() if s.GetPrimAtPath(ground)]:
                    for i in range(num_envs):
                        Sdf.CopySpec(layer, ground, layer, f"/World/envs/env_{i}/{visual_child}")
                for i in range(num_envs):
                    for p in Usd.PrimRange(stage.GetPrimAtPath(f"/World/envs/env_{i}/{visual_child}")):
                        if p.HasAPI(UsdPhysics.CollisionAPI) or p.GetTypeName() == "Plane":
                            p.SetActive(False)
                for p in Usd.PrimRange(src):
                    if p.GetName() == hide_child:
                        UsdGeom.Imageable(p).MakeInvisible()
                log(f"floor_per_env: visual copy of {ground} under {num_envs} envs, global collision plane kept")
            else:
                log(f"floor_per_env: {ground} not found, nothing copied")
        return reset(self, *a, **k)

    SimulationContext.reset = patched


def refresh_cameras(env, names):
    """Render once and force the camera buffers to the current state (after restoring some envs)."""
    env.sim.render()
    for name in names:
        env.scene[name].update(0.0, force_recompute=True)


def reset_envs_seeded(env, env_ids, seeds):
    """Reset only env_ids, each with its own torch seed, through the task's own reset events (randomization).
    Use when an episode spec is a seed rather than a recorded state. One env per call so an env's start does not
    depend on which other envs are reset with it."""
    import torch

    for i, seed in zip(env_ids, seeds):
        torch.manual_seed(int(seed))
        env._reset_idx(torch.tensor([int(i)], device=env.device))
    env.scene.write_data_to_sim()
    env.sim.forward()
