#!/bin/bash
# Round-7 self-training: verified adapted programs (retrieve-and-adapt candidates that pass the hidden
# checks, and for MBPP also agree with the reference on generated inputs) become documents, learned
# sketches and entries of the adaptation corpus. Judged on the 20 held-out curriculum tasks: the full
# solver before (round-6 documents) and after (plus the adapted programs).
cd "$(dirname "$0")"
set -u
D=results/st7
mkdir -p $D
export OPENBLAS_NUM_THREADS=1
export PLC_MINED_INDEX=data/corpus6/index6.pkl PLC_CODELM=data/mined4/codelm.pkl PLC_ALIGN=data/mined4/align.pkl
export PLC_MINED_PRIOR=data/mined4/prior_counts.pkl:0.02+data/corpus6/counts_conala01.pkl:0.1
export PLC_CONALA_INDEX=data/corpus6/conala_index.pkl
EXTRA=results/st4/cur_eval.jsonl,results/st4/cur_train_r0.jsonl,results/st4/cur_train_r1.jsonl,results/st6/mut_p1.jsonl,results/st6/mut_p2.jsonl,results/st6/mut_p3.jsonl
export PLC_EXTRA_TASKS=$EXTRA
# adapted candidates on the round-6 self-training tasks (mutants; references known)
export PLC_ADAPT_CORPUS=data/corpus6/adapt_corpus.pkl
cat results/st6/train_p1.jsonl results/st6/train_p2.jsonl results/st6/train_p3.jsonl > $D/mut_pools.jsonl
python3.12 -W ignore adapt7.py pool $D/mut_pools.jsonl $D/mut_adapt.jsonl > $D/mut_adapt.log 2>&1
# harvest verified adapted programs
PLC_HARVEST_SOURCES=adapt python3.12 learn.py harvest results/pools/m7a-train200.jsonl,$D/mut_adapt.jsonl $D/adapted.jsonl --all > $D/learn.log 2>&1
cat data/learned_docs6.jsonl $D/adapted.jsonl > $D/docs7.jsonl
python3.12 learned_sketch.py build $D/docs7.jsonl $D/lib7.jsonl >> $D/learn.log 2>&1
cp $D/docs7.jsonl data/learned_docs7.jsonl
OPTS="--budget 8 --workers 1 --nsearch 40 --fresh --trust -1 --sketch --sketch-budget 3 --mined"
export PLC_LEARNED_DOCS=data/learned_docs6.jsonl PLC_SKETCH_LIB=data/learned_sketches6.jsonl PLC_ADAPT_CORPUS=data/corpus6/adapt_corpus.pkl
python3.12 -W ignore pool.py file:results/st4/cur_eval.jsonl $D/eval_before.jsonl $OPTS >> $D/log 2>&1
python3.12 -u adapt7.py build data/corpus6/adapt_corpus7.pkl data/learned_docs7.jsonl >> $D/learn.log 2>&1
export PLC_LEARNED_DOCS=data/learned_docs7.jsonl PLC_SKETCH_LIB=$D/lib7.jsonl PLC_ADAPT_CORPUS=data/corpus6/adapt_corpus7.pkl
python3.12 -W ignore pool.py file:results/st4/cur_eval.jsonl $D/eval_after.jsonl $OPTS >> $D/log 2>&1
echo finished > $D/done
