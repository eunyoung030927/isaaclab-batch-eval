#!/bin/bash
# One DexVerse evaluation cell with the batched evaluator (run inside the Isaac Lab container).
# usage: run_cell.sh <model key> <Dexverse task id> <hand> <episodes, e.g. 0-49> <out dir>
# env:
#   DVEVAL_ROOT    folder with dv_<commit>/ (DexVerse), wrist_calib_*/ (cross_dex code + wrist calibration), demos/, models/
#   ISAAC_PYTHON   Isaac Sim python.sh                      (default /workspace/isaaclab/_isaac_sim/python.sh)
#   SIDE_PYTHON    python with numpy/scipy/torch for the conversion side (cross_dex dexverse_xlvla deps)
#   NUM_ENVS (50), MAX_STEPS (3000), REFILL (1), GPU (CUDA_VISIBLE_DEVICES of this cell, 0),
#   PI05_MAX_BATCH (micro-batch of the model forward: 50 fits a 32 GB 5090 next to 50 envs, use 16 on a 24 GB card)
set -u
KEY=$1; TASK=$2; HAND=$3; EPS=$4; OUT=$5
HERE=$(cd "$(dirname "$0")" && pwd)
R=${DVEVAL_ROOT:?set DVEVAL_ROOT}; DV=$(ls -d $R/dv_* | head -1); W=$(ls -d $R/wrist_calib_* | head -1)
ISAAC_PYTHON=${ISAAC_PYTHON:-/workspace/isaaclab/_isaac_sim/python.sh}
SIDE=${SIDE_PYTHON:?set SIDE_PYTHON}
DVEVAL_ROOT=$R WRIST_CALIB=$W $SIDE $HERE/make_cell.py $KEY $TASK $HAND $OUT > /dev/null || exit 1
DEMOS=$R/demos/${TASK}_${HAND}_right.pkl
[ -f $DEMOS ] || { echo "no demos $DEMOS"; exit 1; }
unset DEXVERSE_FINGER_DRIVE DEXVERSE_DRIVE_SPECS DEXVERSE_OBJECT_MATERIAL DEXVERSE_DUMMY_LINK_MASS
export DEXVERSE_ROOT=$DV PYTHONPATH=$DV/source/dexverse DEXVERSE_ROBOT_AGENTS=$DV/source/dexverse/dexverse/robot_agents \
  XLVLA_SIDE_PYTHON=$SIDE XLVLA_SIDE_PATH=$W/code/DexLatent:$W/code/cross_dex/cross_dex/baselines/xlvla:$W/pydeps \
  XLVLA_EXTRA_URDF=$W/xlvla_extra XLVLA_URDF_CACHE=$W/urdf_cache OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${GPU:-0} \
  PI05_MAX_BATCH=${PI05_MAX_BATCH:-16} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
X=""; [ "${REFILL:-1}" = 1 ] && X="--refill"
cd $DV
# Never pass --device cuda:1 to Isaac: pick the GPU with CUDA_VISIBLE_DEVICES (GPU=1) and keep cuda:0 inside.
exec $ISAAC_PYTHON $HERE/run_eval.py --demos $DEMOS --ckpt $OUT --output_dir $OUT/eval --episodes $EPS \
  --num_envs ${NUM_ENVS:-50} --max_steps ${MAX_STEPS:-3000} --device cuda:0 --headless $X ${EXTRA:-}
