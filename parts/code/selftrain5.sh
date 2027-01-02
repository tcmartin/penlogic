#!/bin/bash
# Round-5 self-training passes. Pass 0 harvests every verified program from all earlier
# labelled training pools. Each later pass re-runs the solver (with
# the verified programs as prior documents, and the grown sketch library) on training tasks that
# had no verified program, keeps what it newly verifies, and grows the documents and the library.
# Verified = passes the task's hidden checks (MBPP training asserts plus agreement with the
# reference on generated inputs for search programs; generated tasks: 40 reference outputs).
cd "$(dirname "$0")"
set -u
PASSES=${PASSES:-2}
D=results/st5
mkdir -p $D
export OPENBLAS_NUM_THREADS=1
export PLC_MINED_INDEX=data/mined4/index.pkl PLC_CODELM=data/mined4/codelm.pkl PLC_ALIGN=data/mined4/align.pkl
export PLC_MINED_PRIOR=data/mined4/prior_counts.pkl:0.02
EXTRA=results/st4/cur_eval.jsonl,results/st4/cur_train_r0.jsonl,results/st4/cur_train_r1.jsonl
OLD=results/pools/v1-train.jsonl,results/pools/v2-train.jsonl,results/pools/r0-synth.jsonl,results/pools/r0v2-synth.jsonl,results/st3/train_mined_r0.jsonl,results/st3/train_synth_r0.jsonl,results/st4/train_mined_r0.jsonl,results/st4/train_cur_r0.jsonl,results/st4/train_mined_r1.jsonl,results/st4/train_cur_r1.jsonl
if [ ! -f $D/docs_p0.jsonl ]; then
  PLC_EXTRA_TASKS=$EXTRA python3.12 learn.py harvest $OLD $D/docs_p0.jsonl --all > $D/learn.log 2>&1
  python3.12 learned_sketch.py build $D/docs_p0.jsonl $D/lib_p0.jsonl >> $D/learn.log 2>&1
fi
OPTS="--budget 10 --workers 2 --nsearch 40 --fresh --trust -1 --sketch --sketch-budget 4 --mined"
for p in $(seq 1 $PASSES); do
  q=$((p - 1))
  export PLC_LEARNED_DOCS=$D/docs_p$q.jsonl PLC_SKETCH_LIB=$D/lib_p$q.jsonl
  python3.12 -W ignore pool.py train $D/mbpp_p$p.jsonl --ids $(cat results/st5_mbpp.ids) $OPTS >> $D/log 2>&1
  python3.12 -W ignore pool.py file:results/st4/cur_train_r0.jsonl $D/cur0_p$p.jsonl --ids $(cat results/st5_cur.ids) $OPTS >> $D/log 2>&1
  python3.12 -W ignore pool.py file:results/st4/cur_train_r1.jsonl $D/cur1_p$p.jsonl --ids $(cat results/st5_cur.ids) $OPTS >> $D/log 2>&1
  PLC_EXTRA_TASKS=$EXTRA python3.12 learn.py harvest $D/mbpp_p$p.jsonl,$D/cur0_p$p.jsonl,$D/cur1_p$p.jsonl $D/new_p$p.jsonl --all >> $D/learn.log 2>&1
  cat $D/docs_p$q.jsonl $D/new_p$p.jsonl > $D/docs_p$p.jsonl
  python3.12 learned_sketch.py build $D/docs_p$p.jsonl $D/lib_p$p.jsonl >> $D/learn.log 2>&1
  echo "pass $p: new verified $(wc -l < $D/new_p$p.jsonl), documents $(wc -l < $D/docs_p$p.jsonl)" >> $D/learn.log
done
echo finished > $D/done
