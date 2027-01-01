#!/bin/bash
# Round-3 self-training: several rounds of search -> check -> keep verified programs -> relearn.
# Training tasks: mined-function tasks 30-89 and the generated tasks of the training families.
# Evaluation every round: mined-function tasks 0-29 (never trained on) and the held-out
# generated families. Learned state per round: prior documents (verified programs), TD
# operation costs and TD sketch-family values. (Mined retrieval is left out here: it is fixed, and
# these rounds learn the search priors; it was also too slow for several rounds at this load.)
cd "$(dirname "$0")"
set -u
ROUNDS=${ROUNDS:-3}
HELD=comp-prev_number,comp-longest_run,comp-words_filter,comp-pair_count,comp-digit_loop,comp-replace_chars,comp-filter_map_sum,std-str,std-statistics
export PLC_MINED_INDEX=data/mined/index.pkl PLC_CODELM=data/mined/codelm.pkl PLC_MINED_PRIOR=data/mined/prior_counts.pkl:0.02
D=results/st3
mkdir -p $D
SYN_TRAIN=$(python3.12 -c "
import sys; sys.path.insert(0,'.')
import selftrain
ids=open('results/pools/r0v2-synth.ids').read().split(',')
print(','.join([i for i in ids if not selftrain.held('synth/'+i)][::3][:40]))")
SYN_HELD=$(python3.12 -c "
import sys; sys.path.insert(0,'.')
import selftrain
ids=open('results/pools/r0v2-synth.ids').read().split(',')
print(','.join([i for i in ids if selftrain.held('synth/'+i)][::3][:30]))")
OPTS="--budget 2 --workers 1 --nsearch 30 --fresh --trust -1 --sketch --sketch-budget 1"
for r in $(seq 0 $ROUNDS); do
  EXTRA=""
  if [ $r -gt 0 ]; then
    export PLC_LEARNED_DOCS=$D/docs_r$r.jsonl PLC_OPCOSTS=$D/opcosts_r$r.json PLC_TD=$D/td_r$r.json
  fi
  # evaluation (held-out mined tasks + held-out generated families)
  python3.12 -W ignore pool.py minedt:0-30 $D/eval_mined_r$r.jsonl $OPTS >> $D/log 2>&1
  python3.12 -W ignore pool.py synth $D/eval_synth_r$r.jsonl --ids $SYN_HELD $OPTS >> $D/log 2>&1
  [ $r -eq $ROUNDS ] && break
  # training pools with the current learned state
  python3.12 -W ignore pool.py minedt:30-90 $D/train_mined_r$r.jsonl $OPTS >> $D/log 2>&1
  python3.12 -W ignore pool.py synth $D/train_synth_r$r.jsonl --ids $SYN_TRAIN $OPTS >> $D/log 2>&1
  # learn: all verified programs so far (every round's training pools) -> documents, TD values
  POOLS=$(ls $D/train_*_r*.jsonl | grep -v beh | tr '\n' ',' | sed 's/,$//')
  n=$((r + 1))
  python3.12 learn.py harvest $POOLS $D/docs_r$n.jsonl >> $D/learn.log 2>&1
  python3.12 td.py $POOLS $D/td_r$n.json $D/opcosts_r$n.json >> $D/learn.log 2>&1
  echo "round $r learned" >> $D/learn.log
done
echo finished > $D/done
