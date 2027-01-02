#!/bin/bash
# Runs the remaining CPU jobs one after another (one heavy process at a time).
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
cd /home/trevor/Projects/Research/nonneural-visual
while systemctl --user is-active -q nnv-combine || systemctl --user is-active -q nnv-wvae; do sleep 30; done
(cd decode && $PY make_tiny_w.py 0.0 > make_tiny_w.log 2>&1)
(cd generate && $PY make_nnv.py 8 > make_nnv8.log 2>&1)
(cd understand && $PY eval_banks.py qwen35_08b real,radial,flat_dct,random,same_gram > eval_banks.log 2>&1)
echo QUEUE_DONE
