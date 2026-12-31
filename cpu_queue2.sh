#!/bin/bash
# After the first queue: weight statistics for the three system maps, then the Glimmer deep
# reading, then Glimmer bank features (CPU), its ridge score and the combination with k-means.
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
cd /home/trevor/Projects/Research/nonneural-visual
while systemctl --user is-active -q nnv-queue; do sleep 30; done
for m in zimage_vae glimmer_vision ltx2_vae; do $PY maps/weight_stats.py $m > maps/stats_$m.log 2>&1; done
cd understand
$PY glimmer_deep.py > glimmer_deep.log 2>&1
CUDA_VISIBLE_DEVICES= PHASE=features $PY eval_banks.py glimmer_mmproj real > glimfeat.log 2>&1
CUDA_VISIBLE_DEVICES= $PY eval_banks.py glimmer_mmproj real >> glimfeat.log 2>&1
$PY combine.py kmeans,glimmer_bank > combine_glimmer.log 2>&1
echo QUEUE2_DONE
