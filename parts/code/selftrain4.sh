#!/bin/bash
# Round-4 self-training. Every round trains on NEW tasks: a fresh curriculum draw (harder each
# round) plus an unused slice of the mined-function tasks, with longer searches on fewer tasks.
# Verified programs feed the word prior, TD values, and a growing learned-sketch library.
# Fixed evaluation every round: 20 mined-function tasks, 20 tasks of the held-out generated
# families, 20 held-out curriculum tasks (levels 1-3, drawn once with another seed).
cd "$(dirname "$0")"
set -u
ROUNDS=${ROUNDS:-2}
D=results/st4
mkdir -p $D
export OPENBLAS_NUM_THREADS=1
export PLC_MINED_INDEX=data/mined/index.pkl PLC_CODELM=data/mined/codelm.pkl PLC_MINED_PRIOR=data/mined/prior_counts.pkl:0.02
SYN_HELD=$(python3.12 -c "
import sys; sys.path.insert(0,'.')
import selftrain
ids=open('results/pools/r0v2-synth.ids').read().split(',')
print(','.join([i for i in ids if selftrain.held('synth/'+i)][1::3][:20]))")
[ -f $D/cur_eval.jsonl ] || python3.12 -c "
import curriculum; curriculum.build(7, 20, '$D/cur_eval.jsonl', seed_base=9000)" >> $D/learn.log 2>&1
# round-0 learned state: programs verified by earlier self-training (rounds 2 and 3)
cat data/learned_docs_r1.jsonl results/st3/docs_r1.jsonl > $D/docs_r0.jsonl
python3.12 learned_sketch.py build $D/docs_r0.jsonl $D/lib_r0.jsonl >> $D/learn.log 2>&1
EVAL="--budget 4 --workers 1 --nsearch 30 --fresh --trust -1 --sketch --sketch-budget 2 --mined"
TRAIN="--budget 8 --workers 1 --nsearch 40 --fresh --trust -1 --sketch --sketch-budget 4 --mined"
EXTRA=$D/cur_eval.jsonl
for r in $(seq 0 $ROUNDS); do
  export PLC_SKETCH_LIB=$D/lib_r$r.jsonl PLC_LEARNED_DOCS=$D/docs_r$r.jsonl
  if [ $r -gt 0 ]; then export PLC_OPCOSTS=$D/opcosts_r$r.json PLC_TD=$D/td_r$r.json; fi
  python3.12 -W ignore pool.py minedt:0-20 $D/eval_mined_r$r.jsonl $EVAL >> $D/log 2>&1
  python3.12 -W ignore pool.py synth $D/eval_synth_r$r.jsonl --ids $SYN_HELD $EVAL >> $D/log 2>&1
  python3.12 -W ignore pool.py file:$D/cur_eval.jsonl $D/eval_cur_r$r.jsonl $EVAL >> $D/log 2>&1
  [ $r -eq $ROUNDS ] && break
  # new training tasks for this round
  python3.12 -c "import curriculum; curriculum.build($r, 20, '$D/cur_train_r$r.jsonl')" >> $D/learn.log 2>&1
  EXTRA=$EXTRA,$D/cur_train_r$r.jsonl
  a=$((20 + 20 * r)); b=$((40 + 20 * r))
  python3.12 -W ignore pool.py minedt:$a-$b $D/train_mined_r$r.jsonl $TRAIN >> $D/log 2>&1
  python3.12 -W ignore pool.py file:$D/cur_train_r$r.jsonl $D/train_cur_r$r.jsonl $TRAIN >> $D/log 2>&1
  # learn from every verified program so far
  n=$((r + 1))
  POOLS=$(ls $D/train_*_r*.jsonl | grep -v "\.beh\." | tr '\n' ',' | sed 's/,$//')
  PLC_EXTRA_TASKS=$EXTRA python3.12 learn.py harvest $POOLS $D/new_r$n.jsonl >> $D/learn.log 2>&1
  cat $D/docs_r0.jsonl $D/new_r$n.jsonl > $D/docs_r$n.jsonl
  python3.12 learned_sketch.py build $D/docs_r$n.jsonl $D/lib_r$n.jsonl >> $D/learn.log 2>&1
  PLC_EXTRA_TASKS=$EXTRA python3.12 td.py $POOLS $D/td_r$n.json $D/opcosts_r$n.json >> $D/learn.log 2>&1
  echo "round $r learned" >> $D/learn.log
done
echo finished > $D/done
