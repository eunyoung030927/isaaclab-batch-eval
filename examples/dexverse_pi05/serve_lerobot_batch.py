#!/usr/bin/env python
"""Batched copy of serve_lerobot.py (adds ("infer_batch", [x, ...]) -> (B, H, D)). LeRobot 0.4.4 pi0.5 inference process for eval_ext.py (protocol of cross_dex pi05/serve.py):
  ("infer", {"image", "wrist_image"[, "left_wrist_image"]: HWC uint8, "state": (D,), "prompt": str}) -> (H, D) float32
  ("close", None) -> exit
--ckpt = LeRobot pretrained_model dir (B200 runs, e.g. Dexverse-CSI/pi05-xlvla-single-20k). Camera slots as in training
(build_lerobot_dv.py): one arm third_person -> base_0_rgb, eye_in_hand -> left_wrist_0_rgb, right slot absent (masked);
two arms + eye_in_hand_left -> left_wrist_0_rgb, eye_in_hand -> right_wrist_0_rgb.
The model is built on the GPU in bf16 (stock layout, projections fp32) and the weights are streamed in, like
xhand_latent/pi05_policy_server.py. --tokenizer overrides the training-machine tokenizer path in the preprocessor."""
import argparse
import os
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--authkey", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--bimanual", action="store_true")
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--check_only", action="store_true")
a = ap.parse_args()

from safetensors import safe_open  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402

PROJ = ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")
CAMS = ({"base_0_rgb": "image", "left_wrist_0_rgb": "left_wrist_image", "right_wrist_0_rgb": "wrist_image"} if a.bimanual
        else {"base_0_rgb": "image", "left_wrist_0_rgb": "wrist_image"})


def log(m):
    print(f"[serve_lerobot] {m}", flush=True)


def orphan_guard(parent=os.getppid()):
    while os.getppid() == parent:
        time.sleep(5)
    os._exit(0)


@torch.no_grad()
def load(ckpt: Path):
    t0 = time.time()
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device, cfg.compile_model, cfg.gradient_checkpointing, cfg.dtype = "cuda", False, False, a.dtype
    dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16 if a.dtype == "bfloat16" else torch.float32)
    try:
        with torch.device("cuda"):
            policy = PI05Policy(cfg)
    finally:
        torch.set_default_dtype(dt)
    for name in PROJ:
        getattr(policy.model, name).float()
    own, got = policy.state_dict(), set()
    with safe_open(ckpt / "model.safetensors", "pt", device="cpu") as f:   # cpu: keeps the GPU peak at the model size
        for k0 in f.keys():
            fixed = policy._fix_pytorch_state_dict_keys({k0: None}, policy.config)
            if not fixed:
                continue
            k = next(iter(fixed))
            k = k if k.startswith("model.") else f"model.{k}"
            if k not in own:
                continue
            t = f.get_tensor(k0)
            assert tuple(t.shape) == tuple(own[k].shape), (k, t.shape, own[k].shape)
            own[k].copy_(t)
            got.add(k)
    ptrs = {own[k].data_ptr() for k in got}
    missing = [k for k in own if k not in got and own[k].data_ptr() not in ptrs and not k.endswith("gemma_expert.lm_head.weight")]
    if missing:
        raise RuntimeError(f"{len(missing)} weights not loaded, e.g. {missing[:5]}")
    policy.eval()
    del own, got, ptrs
    torch.cuda.empty_cache()   # the streamed checkpoint tensors stay in the caching allocator otherwise (~14 GiB reserved)
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(ckpt), preprocessor_overrides={
        "device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": a.tokenizer}})
    log(f"loaded {ckpt} in {time.time() - t0:.0f} s, chunk {cfg.chunk_size}, dtype {a.dtype}, "
        f"GPU {torch.cuda.memory_allocated() / 2**30:.2f} GiB (reserved {torch.cuda.memory_reserved() / 2**30:.2f})")
    return policy, cfg, pre, post


policy, cfg, pre, post = load(Path(a.ckpt))


@torch.inference_mode()
def infer(x: dict) -> np.ndarray:
    batch = {f"observation.images.{slot}": torch.from_numpy(np.ascontiguousarray(x[src])).permute(2, 0, 1)[None].float() / 255.0
             for slot, src in CAMS.items()}
    batch["observation.state"] = torch.as_tensor(x["state"], dtype=torch.float32)[None]
    batch["task"] = [x["prompt"]]
    act = policy.predict_action_chunk(pre(batch))
    return post(act)[0].float().cpu().numpy()


if a.check_only:
    rng = np.random.default_rng(0)
    d = cfg.input_features["observation.state"].shape[0]
    x = {v: rng.integers(0, 255, (480, 640, 3), np.uint8) for v in CAMS.values()}
    x.update(state=np.zeros(d, np.float32), prompt="grasp the pan")
    for i in range(3):
        t0 = time.perf_counter()
        y = infer(x)
        log(f"check {i}: {y.shape} in {1000 * (time.perf_counter() - t0):.0f} ms, finite {np.isfinite(y).all()}, "
            f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, reserved {torch.cuda.memory_reserved() / 2**30:.2f}")
    raise SystemExit(0)

MAX_BATCH = int(os.environ.get("PI05_MAX_BATCH", "50"))


@torch.inference_mode()
def infer_batch(xs: list) -> np.ndarray:
    """Same as infer() for a list of inputs, in micro-batches of PI05_MAX_BATCH; -> (B, H, D)."""
    out = []
    for s in range(0, len(xs), MAX_BATCH):
        part = xs[s:s + MAX_BATCH]
        batch = {f"observation.images.{slot}": torch.from_numpy(np.stack([np.ascontiguousarray(x[src]) for x in part]))
                 .cuda().permute(0, 3, 1, 2).float() / 255.0 for slot, src in CAMS.items()}
        batch["observation.state"] = torch.as_tensor(np.stack([x["state"] for x in part]), dtype=torch.float32)
        batch["task"] = [x["prompt"] for x in part]
        act = policy.predict_action_chunk(pre(batch))
        out.append(post(act).float().cpu().numpy())
    return np.concatenate(out, 0)


threading.Thread(target=orphan_guard, daemon=True).start()
with Listener(("127.0.0.1", a.port), authkey=a.authkey.encode()) as listener, listener.accept() as conn:
    n = 0
    while True:
        kind, x = conn.recv()
        if kind == "close":
            break
        t0 = time.perf_counter()
        y = infer_batch(x) if kind == "infer_batch" else infer(x)
        n += 1
        if n <= 3 or n % 50 == 0:
            log(f"call {n} ({kind}, {len(x) if kind == 'infer_batch' else 1}): {1000 * (time.perf_counter() - t0):.0f} ms, "
                f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        conn.send(np.asarray(y, np.float32))
