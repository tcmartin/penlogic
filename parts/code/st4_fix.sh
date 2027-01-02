#!/bin/bash
# Redo round 1's learning step (the first attempt read behaviour-cache files as pools and
# failed), then run the round-2 evaluation.
cd "$(dirname "$0")"
D=results/st4
export OPENBLAS_NUM_THREADS=1
export PLC_MINED_INDEX=data/mined/index.pkl PLC_CODELM=data/mined/codelm.pkl PLC_MINED_PRIOR=data/mined/prior_counts.pkl:0.02
EXTRA=$D/cur_eval.jsonl,$D/cur_train_r0.jsonl,$D/cur_train_r1.jsonl
POOLS=$(ls $D/train_*_r*.jsonl | grep -v "\.beh\." | tr '\n' ',' | sed 's/,$//')
echo "redo round 1 learning from $POOLS" >> $D/learn.log
PLC_EXTRA_TASKS=$EXTRA python3.12 learn.py harvest $POOLS $D/new_r2.jsonl >> $D/learn.log 2>&1
cat $D/docs_r0.jsonl $D/new_r2.jsonl > $D/docs_r2.jsonl
python3.12 learned_sketch.py build $D/docs_r2.jsonl $D/lib_r2.jsonl >> $D/learn.log 2>&1
PLC_EXTRA_TASKS=$EXTRA python3.12 td.py $POOLS $D/td_r2.json $D/opcosts_r2.json >> $D/learn.log 2>&1
SYN_HELD=$(python3.12 -c "
import sys; sys.path.insert(0,'.')
import selftrain
ids=open('results/pools/r0v2-synth.ids').read().split(',')
print(','.join([i for i in ids if selftrain.held('synth/'+i)][1::3][:20]))")
EVAL="--budget 4 --workers 1 --nsearch 30 --fresh --trust -1 --sketch --sketch-budget 2 --mined"
export PLC_SKETCH_LIB=$D/lib_r2.jsonl PLC_LEARNED_DOCS=$D/docs_r2.jsonl PLC_OPCOSTS=$D/opcosts_r2.json PLC_TD=$D/td_r2.json
python3.12 -W ignore pool.py minedt:0-20 $D/eval_mined_r2.jsonl $EVAL >> $D/log 2>&1
python3.12 -W ignore pool.py synth $D/eval_synth_r2.jsonl --ids $SYN_HELD $EVAL >> $D/log 2>&1
python3.12 -W ignore pool.py file:$D/cur_eval.jsonl $D/eval_cur_r2.jsonl $EVAL >> $D/log 2>&1
echo finished > $D/done
