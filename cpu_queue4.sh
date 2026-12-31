#!/bin/bash
# Replaces queue 3 after the Glimmer deep reading: LTX stats, the second token-lens try,
# then the Glimmer bank classification.
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
cd /home/trevor/Projects/Research/nonneural-visual
while pgrep -f "python glimmer_deep.py" > /dev/null; do sleep 20; done
systemctl --user stop nnv-queue3
$PY maps/weight_stats.py ltx2_vae > maps/stats_ltx2_vae.log 2>&1
(cd understand && $PY glimmer_lens2.py > glimmer_lens2.log 2>&1)
cd understand
CUDA_VISIBLE_DEVICES= PHASE=features $PY eval_banks.py glimmer_mmproj real > glimfeat.log 2>&1
CUDA_VISIBLE_DEVICES= $PY eval_banks.py glimmer_mmproj real >> glimfeat.log 2>&1
$PY combine.py kmeans,glimmer_bank > combine_glimmer.log 2>&1
echo QUEUE4_DONE
