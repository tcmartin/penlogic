#!/bin/bash
# Extraction pass 1 on CPU: dev split (ranks 0-24) and 200 training images per class (ranks 25-224).
# A GPU extractor can join the same pass with EXTRACT_ORDER=desc and device cuda (see README).
PY=/home/trevor/anaconda3/envs/cool/bin/python3
D=/home/trevor/Projects/Research/nonneural-visual/imagenet
[ -z "$1" ] && systemd-run --user --unit=inet-extract-cpu -p MemoryMax=12G -p MemorySwapMax=2G -p OOMScoreAdjust=800 -p Nice=10 --collect \
  --working-directory=$D bash -c "$PY extract.py $D/model 4 cpu dev:0:25 train:25:225 >> /srv/ai/projects/nonneural-visual/imagenet/extract_cpu.log 2>&1"
# GPU extractor joining the same pass from the last shard downwards (waits in gpu_run.sh until the GPU has room).
if [ "$1" = "gpu" ]; then
systemd-run --user --unit=inet-extract-gpu -p MemoryMax=12G -p MemorySwapMax=2G -p OOMScoreAdjust=800 -p Nice=10 --collect \
  --setenv=EXTRACT_ORDER=desc --setenv=GPU_CAP_MB=95 --setenv=GPU_BATCH=2 --working-directory=$D bash -c "$D/gpu_retry.sh 400 $PY extract.py $D/model 2 cuda dev:0:25 train:25:225 >> /srv/ai/projects/nonneural-visual/imagenet/extract_gpu.log 2>&1"
fi
# Pass R: every remaining training image (ranks 225 and up), CPU. Memory capped at 4 GB (RAM is tight).
if [ "$1" = "rest" ]; then
systemd-run --user --unit=inet-extractR-cpu -p MemoryMax=4G -p MemorySwapMax=2G -p OOMScoreAdjust=800 -p Nice=10 --collect \
  --working-directory=$D bash -c "$PY extract.py $D/model 4 cpu trainR:225:2000 >> /srv/ai/projects/nonneural-visual/imagenet/extractR_cpu.log 2>&1"
fi
if [ "$1" = "restgpu" ]; then
systemd-run --user --unit=inet-extractR-gpu -p MemoryMax=4G -p MemorySwapMax=2G -p OOMScoreAdjust=800 -p Nice=10 --collect \
  --setenv=EXTRACT_ORDER=desc --setenv=GPU_CAP_MB=90 --setenv=GPU_BATCH=2 --working-directory=$D bash -c "$D/gpu_retry.sh 400 $PY extract.py $D/model 2 cuda trainR:225:2000 >> /srv/ai/projects/nonneural-visual/imagenet/extractR_gpu.log 2>&1"
fi
# Mirrored dev images, for the test-time flip experiment.
if [ "$1" = "devflip" ]; then
systemd-run --user --unit=inet-extract-devflip -p MemoryMax=3G -p MemorySwapMax=1G -p OOMScoreAdjust=800 -p Nice=10 --collect \
  --setenv=EXTRACT_FLIP=1 --working-directory=$D bash -c "$PY extract.py $D/model 2 cpu devflip:0:25 >> /srv/ai/projects/nonneural-visual/imagenet/extract_devflip.log 2>&1"
fi
if [ "$1" = "restgpu4" ]; then
systemd-run --user --unit=inet-extractR-gpu -p MemoryMax=4G -p MemorySwapMax=2G -p OOMScoreAdjust=800 -p Nice=10 --collect \
  --setenv=EXTRACT_ORDER=desc --setenv=GPU_CAP_MB=180 --setenv=GPU_BATCH=4 --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --working-directory=$D bash -c "$D/gpu_retry.sh 490 $PY extract.py $D/model 3 cuda trainR:225:2000 >> /srv/ai/projects/nonneural-visual/imagenet/extractR_gpu.log 2>&1"
fi
