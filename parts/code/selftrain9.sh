#!/bin/bash
# Round-9 self-training: verified statement programs (stmt9.py candidates that pass the hidden checks, and
# for MBPP training tasks also agree with the reference on generated inputs) become documents for the word
# prior, learned sketches, and documents for the statement-skeleton prior. Judged on the 20 held-out
# curriculum tasks: the full round-9 solver before (round-6 documents and sketches, corpus-only skeleton
# prior) and after (plus the statement programs).
cd "$(dirname "$0")"
set -u
D=results/r9/st
mkdir -p $D
export OPENBLAS_NUM_THREADS=1
export PLC_MINED_INDEX=data/corpus6/index6.pkl PLC_CODELM=data/mined4/codelm.pkl PLC_ALIGN=data/mined4/align.pkl
export PLC_MINED_PRIOR=data/mined4/prior_counts.pkl:0.02+data/corpus6/counts_conala01.pkl:0.1
export PLC_CONALA_INDEX=data/corpus6/conala_index.pkl
export PLC_EXTRA_TASKS=results/st4/cur_eval.jsonl,results/st4/cur_train_r0.jsonl,results/st4/cur_train_r1.jsonl,results/st6/mut_p1.jsonl,results/st6/mut_p2.jsonl,results/st6/mut_p3.jsonl
# 1. statement candidates on the training tasks (MBPP training sample, mutants, curriculum training tasks)
python3.12 -W ignore score9.py gen $D/train_stmt.jsonl --budget 6 --workers 2 --keyfile $D/train.keys > $D/gen.log 2>&1
# 2. harvest verified statement programs
PLC_HARVEST_SOURCES=stmt python3.12 learn.py harvest $D/train_stmt.jsonl $D/stmt_docs.jsonl --all > $D/learn.log 2>&1
cat data/learned_docs6.jsonl $D/stmt_docs.jsonl > data/learned_docs9.jsonl
python3.12 learned_sketch.py build data/learned_docs9.jsonl data/learned_sketches9.jsonl >> $D/learn.log 2>&1
python3.12 stmt9.py prior data/stmt9_prior_st.json $D/stmt_docs.jsonl >> $D/learn.log 2>&1
# 3. held-out curriculum, before and after
OPTS="--budget 8 --workers 2 --nsearch 40 --fresh --trust -1 --sketch --sketch-budget 3 --mined"
PLC_STMT9=6 PLC_LEARNED_DOCS=data/learned_docs6.jsonl PLC_SKETCH_LIB=data/learned_sketches6.jsonl \
  python3.12 -W ignore pool.py file:results/st4/cur_eval.jsonl $D/eval_before.jsonl $OPTS > $D/eval.log 2>&1
PLC_STMT9=6 PLC_LEARNED_DOCS=data/learned_docs9.jsonl PLC_SKETCH_LIB=data/learned_sketches9.jsonl \
  PLC_STMT9_PRIOR=data/stmt9_prior_st.json \
  python3.12 -W ignore pool.py file:results/st4/cur_eval.jsonl $D/eval_after.jsonl $OPTS >> $D/eval.log 2>&1
echo finished > $D/done
