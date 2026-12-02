"""Write <out>/server.json for one evaluation cell of a DexVerse model (see eval_ext.py).
usage: python make_cell.py <model key> <Dexverse task id> <hand> <out dir>
Paths default to our container layout; override with DVEVAL_ROOT, WRIST_CALIB, PI05_PYTHON, GROOT_PYTHON."""
import json
import os
import sys

R = os.environ.get("DVEVAL_ROOT", "/workspace/xhand/dveval_261127")
W = os.environ.get("WRIST_CALIB", f"{R}/wrist_calib_261123")
PI05_PY = os.environ.get("PI05_PYTHON", "/workspace/xhand/envs/pi05_eval/bin/python")   # LeRobot 0.4.4 venv
GROOT_PY = os.environ.get("GROOT_PYTHON", f"{R}/Isaac-GR00T/.venv/bin/python")
OFFLINE = {"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
# old-minus-new wrist origin in the canonical wrist frame per hand (fit on data/dexverse_xlvla_single vs
# dexverse_xlvla_mount_single; spread over tasks <= 0.03 mm)
MOUNT = {"allegro": [0.1681803, 0.0, -0.0365831], "inspire": [0.1060326, 0.0, -0.0530163],
         "leap": [0.1135571, -0.0019854, -0.0676656], "shadow": [0.3419897, 1.6e-06, -0.057478],
         "sharpa": [0.1285727, 4.77e-05, -0.0493379], "wuji": [0.1031484, 0.0003405, -0.0479127]}


def lerobot(name, mount=False):
    ck = f"{R}/models/{name}"
    return dict(backend="lerobot", python=PI05_PY, policy_ckpt=ck, mount=mount,
                serve_args=["--tokenizer", f"{ck}/paligemma_tokenizer_hf"], serve_env=OFFLINE)


def groot(name, bimanual):
    return dict(backend="groot", python=GROOT_PY, policy_ckpt=f"{R}/models/{name}", bimanual=bimanual,
                serve_args=["--bimanual"] if bimanual else [],
                serve_env=dict(OFFLINE, HF_HOME=f"{R}/groot_hf", LD_LIBRARY_PATH=f"{R}/ffmpeg_lib"))


MODELS = {
    "pi05_xlvla_single_20k": lerobot("pi05-xlvla-single-20k"),
    "pi05_mount_single_20k": lerobot("pi05-cross-dex-hand-mount-single-20k", mount=True),
    "groot_single_20k": groot("groot-n17-xlvla-single-20k", False),
    "groot_single_40k": groot("groot-n17-xlvla-single-40k", False),
    "groot_bimanual_20k": groot("groot-n17-xlvla-bimanual-20k", True),
    "groot_bimanual_40k": groot("groot-n17-xlvla-bimanual-40k", True),
}

key, task, hand, out = sys.argv[1:5]
m = dict(MODELS[key])
cfg = dict(m, hand=hand, task=task, wrist=f"{W}/out/wrist_calib_{task}.json", names_json=f"{R}/action_names.json",
           bimanual=bool(m.get("bimanual")), replan=10, log_dir=f"{out}/timing", model=key)
if cfg.pop("mount", False):
    cfg["mount_offset"] = MOUNT[hand]
os.makedirs(out, exist_ok=True)
json.dump(cfg, open(f"{out}/server.json", "w"), indent=1)
print(json.dumps(cfg))
