#!/bin/bash
# Runs the weight-reading jobs one after another (one heavy process at a time).
cd /home/trevor/Projects/Research/nonneural-lm/mechanisms-deep
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
while systemctl --user is-active --quiet deepw-map-q08; do sleep 10; done
$PY -u ngram_tok.py cache/enwiki400m.u32 cache/ngram_eval.npz > logs/ngram_enwiki.log 2>&1
$PY -u map_stats.py glimmer > logs/map_glimmer.log 2>&1
$PY -u map_stats.py qwen4 > logs/map_qwen4.log 2>&1
[ -f cache/engram_hash_test.json ] || $PY -u engram_probe.py > logs/engram_probe.log 2>&1
$PY -u composition.py q08 > logs/comp_q08.log 2>&1
$PY -u composition.py glimmer > logs/comp_glimmer.log 2>&1
$PY -u composition.py qwen4 > logs/comp_qwen4.log 2>&1
echo queue1 done
