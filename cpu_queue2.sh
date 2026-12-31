#!/bin/bash
# After the first queue: Glimmer deep-layer reading, then Glimmer bank features on the CPU
# (the GPU had only ~1 GB free), its ridge score and the combination with k-means features.
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
cd /home/trevor/Projects/Research/nonneural-visual/understand
while systemctl --user is-active -q nnv-queue; do sleep 30; done
$PY glimmer_deep.py > glimmer_deep.log 2>&1
CUDA_VISIBLE_DEVICES= PHASE=features $PY eval_banks.py glimmer_mmproj real > glimfeat.log 2>&1
CUDA_VISIBLE_DEVICES= $PY eval_banks.py glimmer_mmproj real >> glimfeat.log 2>&1
$PY combine.py kmeans,glimmer_bank > combine_glimmer.log 2>&1
echo QUEUE2_DONE
