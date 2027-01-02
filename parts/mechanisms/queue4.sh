#!/bin/bash
# Follows queue3: relation heads, cross-model smoothing comparison, Qwen4 OV, Glimmer early neurons,
# Qwen4 wiring. One heavy process at a time.
cd /home/trevor/Projects/Research/nonneural-lm/mechanisms-deep
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
while systemctl --user is-active --quiet deepw-queue3; do sleep 20; done
run() { name=$1; shift; echo "$(date +%T) start $name"; "$@" > logs/$name.log 2>&1; echo "$(date +%T) end $name rc=$?"; }
run relation_tables $PY -u relation_tables.py
run smooth_compare $PY -u smooth_compare.py q08_embed glimmer_embed glimmer_out glimmer_pred
run lm_buckets_all $PY -u lm_buckets.py cache/comp_engram_smooth.npz cache/comp_embed_smooth.npz cache/comp_q08_embed_smooth.npz cache/comp_glimmer_embed_smooth.npz cache/comp_glimmer_out_smooth.npz cache/comp_glimmer_pred_smooth.npz
run ov_qwen4 $PY -u ov_heads.py qwen4 12000
run mlp_glimmer_early $PY -u mlp_neurons.py glimmer 0,1,2,3
run tables_neurons $PY -u make_tables.py neurons 0,1,2,3
run lm_tables4 $PY -u lm_tables.py cache/ngram_eval.npz tables/glimmer_neuron_facts.npz
run comp_qwen4 $PY -u composition.py qwen4
echo queue4 done
run lm_final $PY -u lm_final.py
echo queue4 final done
