#!/bin/bash
# Round-6 self-training: new tasks every pass, made by mutating verified programs (mutate.py: swap an
# operation with its words, change a shared constant, compose two programs), tests from running the
# mutants, kept only if the description retrieves the program's operations (round trip). The solver
# runs on the new tasks; every verified program becomes a prior document and a learned sketch, and the
# next pass mutates the enlarged set. Fixed evaluation before and after: the 20 held-out curriculum tasks.
cd "$(dirname "$0")"
set -u
PASSES=${PASSES:-3}
D=results/st6
mkdir -p $D
export OPENBLAS_NUM_THREADS=1
export PLC_MINED_INDEX=data/corpus6/index6.pkl PLC_CODELM=data/mined4/codelm.pkl PLC_ALIGN=data/mined4/align.pkl
export PLC_MINED_PRIOR=data/mined4/prior_counts.pkl:0.02+data/corpus6/counts_conala01.pkl:0.1
export PLC_CONALA_INDEX=data/corpus6/conala_index.pkl
EXTRA=results/st4/cur_eval.jsonl,results/st4/cur_train_r0.jsonl,results/st4/cur_train_r1.jsonl
OPTS="--budget 8 --workers 2 --nsearch 40 --fresh --trust -1 --sketch --sketch-budget 3 --mined"
cp data/learned_docs5.jsonl $D/docs_p0.jsonl
cp data/learned_sketches5.jsonl $D/lib_p0.jsonl
export PLC_LEARNED_DOCS=$D/docs_p0.jsonl PLC_SKETCH_LIB=$D/lib_p0.jsonl
python3.12 -W ignore pool.py file:results/st4/cur_eval.jsonl $D/eval_p0.jsonl $OPTS >> $D/log 2>&1
for p in $(seq 1 $PASSES); do
  q=$((p - 1))
  export PLC_LEARNED_DOCS=$D/docs_p$q.jsonl PLC_SKETCH_LIB=$D/lib_p$q.jsonl
  PLC_EXTRA_TASKS=$EXTRA python3.12 -W ignore mutate.py $D/docs_p$q.jsonl $D/mut_p$p.jsonl --n 30 --seed $p >> $D/learn.log 2>&1
  EXTRA=$EXTRA,$D/mut_p$p.jsonl
  python3.12 -W ignore pool.py file:$D/mut_p$p.jsonl $D/train_p$p.jsonl $OPTS >> $D/log 2>&1
  PLC_EXTRA_TASKS=$EXTRA python3.12 learn.py harvest $D/train_p$p.jsonl $D/new_p$p.jsonl >> $D/learn.log 2>&1
  cat $D/docs_p$q.jsonl $D/new_p$p.jsonl > $D/docs_p$p.jsonl
  python3.12 learned_sketch.py build $D/docs_p$p.jsonl $D/lib_p$p.jsonl >> $D/learn.log 2>&1
  echo "pass $p: new tasks $(wc -l < $D/mut_p$p.jsonl), newly verified $(wc -l < $D/new_p$p.jsonl), documents $(wc -l < $D/docs_p$p.jsonl), sketches $(wc -l < $D/lib_p$p.jsonl)" >> $D/learn.log
done
export PLC_LEARNED_DOCS=$D/docs_p$PASSES.jsonl PLC_SKETCH_LIB=$D/lib_p$PASSES.jsonl
python3.12 -W ignore pool.py file:results/st4/cur_eval.jsonl $D/eval_p$PASSES.jsonl $OPTS >> $D/log 2>&1
echo finished > $D/done
