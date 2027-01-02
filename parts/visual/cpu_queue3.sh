#!/bin/bash
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
cd /home/trevor/Projects/Research/nonneural-visual
$PY maps/weight_stats.py glimmer_vision > maps/stats_glimmer_vision.log 2>&1
(cd understand && $PY glimmer_deep.py > glimmer_deep.log 2>&1)
$PY maps/weight_stats.py ltx2_vae > maps/stats_ltx2_vae.log 2>&1
cd understand
CUDA_VISIBLE_DEVICES= PHASE=features $PY eval_banks.py glimmer_mmproj real > glimfeat.log 2>&1
CUDA_VISIBLE_DEVICES= $PY eval_banks.py glimmer_mmproj real >> glimfeat.log 2>&1
$PY combine.py kmeans,glimmer_bank > combine_glimmer.log 2>&1
echo QUEUE3_DONE
