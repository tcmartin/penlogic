#!/bin/bash
# Follows queue2: late-layer OV reading and its table, then the LM test of everything.
cd /home/trevor/Projects/Research/nonneural-lm/mechanisms-deep
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
while systemctl --user is-active --quiet deepw-queue2; do sleep 20; done
run() { name=$1; shift; echo "$(date +%T) start $name"; "$@" > logs/$name.log 2>&1; echo "$(date +%T) end $name rc=$?"; }
run ov_select $PY -u ov_select.py
run tables_late $PY -u make_tables.py late
run lm_tables3 $PY -u lm_tables.py cache/ngram_eval.npz tables/glimmer_late_ov.npz tables/glimmer_late_ov_k8.npz
echo queue3 done
