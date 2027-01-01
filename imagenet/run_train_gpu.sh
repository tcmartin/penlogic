#!/bin/bash
# usage: [NEED=540 CAP=220 ROWCHUNK=128 CLF_SETS=...] run_train_gpu.sh UNIT NAME PASSES LR [WD C M INIT GAMMA]
PY=/home/trevor/anaconda3/envs/cool/bin/python3
D=/home/trevor/Projects/Research/nonneural-visual/imagenet
unit=$1; shift
systemd-run --user --unit=$unit -p MemoryMax=3G -p MemorySwapMax=1G -p OOMScoreAdjust=800 -p Nice=10 --collect \
  --setenv=GPU_CAP_MB=${CAP:-220} --setenv=CLF_ROWCHUNK=${ROWCHUNK:-128} --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  ${CLF_SETS:+--setenv=CLF_SETS=$CLF_SETS} --working-directory=$D \
  bash -c "$D/gpu_retry.sh ${NEED:-540} $PY train_gpu.py $D/model $* >> /srv/ai/projects/nonneural-visual/imagenet/$unit.log 2>&1"
