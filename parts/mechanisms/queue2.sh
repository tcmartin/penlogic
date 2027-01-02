#!/bin/bash
# Job queue: maps, tables, the LM experiment, composition and OV jobs, one heavy process at a time.
cd /home/trevor/Projects/Research/nonneural-lm/mechanisms-deep
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
run() { name=$1; shift; echo "$(date +%T) start $name"; "$@" > logs/$name.log 2>&1; echo "$(date +%T) end $name rc=$?"; }
run map_glimmer $PY -u map_stats.py glimmer
run map_qwen4 $PY -u map_stats.py qwen4
run tables_selector $PY -u make_tables.py selector
run tables_embnn $PY -u make_tables.py embnn
run lm_tables1 $PY -u lm_tables.py cache/ngram_eval.npz tables/glimmer_selector_bigram.npz tables/glimmer_selector_bigram_k8.npz tables/glimmer_embed_neighbours.npz
run comp_q08 $PY -u composition.py q08
run comp_qwen4 $PY -u composition.py qwen4
run ov_glimmer $PY -u ov_heads.py glimmer 12000
run tables_ov $PY -u make_tables.py ovbands glimmer
run tables_cooc $PY -u make_tables.py cooc
run lm_tables2 $PY -u lm_tables.py cache/ngram_eval.npz tables/glimmer_ov_early.npz tables/glimmer_ov_middle.npz tables/glimmer_ov_late.npz tables/glimmer_ov_all.npz tables/corpus_cooc_pmi.npz
run comp_glimmer $PY -u composition.py glimmer
echo queue2 done
