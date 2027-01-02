#!/bin/bash
# Expert iteration, round 1: learn from the programs verified in round 0 (training families of
# the generated tasks + MBPP training tasks), then search again on held-out families and on a
# subset of MBPP training tasks (their own programs are left out of the prior: leave-one-out).
cd "$(dirname "$0")"
while [ ! -f results/pools/r0v2-synth.done ]; do sleep 60; done
HELD=comp-prev_number,comp-longest_run,comp-words_filter,comp-pair_count,comp-digit_loop,comp-replace_chars,comp-filter_map_sum,std-str,std-statistics
[ -f data/learned_docs_r1.jsonl ] || python3.12 learn.py harvest results/pools/r0v2-synth.jsonl,results/pools/v2-train.jsonl,results/pools/v1-train.jsonl data/learned_docs_r1.jsonl --all --exclude-families $HELD >> results/round1.log 2>&1
# operation and sketch-family values by TD over the round-0 derivations (held-out families excluded)
python3.12 td.py results/pools/r0v2-synth.jsonl,results/pools/v2-train.jsonl,results/pools/v1-train.jsonl data/td_values_r1.json data/op_costs_r1.json --exclude-families $HELD >> results/round1.log 2>&1
IDS=$(python3.12 -c "
import sys; sys.path.insert(0,'.')
import selftrain
ids=open('results/pools/r0v2-synth.ids').read().split(',')
print(','.join(i for i in ids if selftrain.held('synth/'+i)))")
TIDS=$(python3.12 -c "print(','.join(open('results/pools/v2-train.ids').read().split(',')[:100]))")
export PLC_OPCOSTS=data/op_costs_r1.json
export PLC_TD=data/td_values_r1.json
python3.12 pool.py synth results/pools/r1-synth-held.jsonl --ids $IDS --budget 6 --workers 4 --nsearch 30 --fresh --trust -1 --sketch --sketch-budget 3 --learned data/learned_docs_r1.jsonl >> results/pools/r1-synth-held.log 2>&1
python3.12 pool.py train results/pools/r1-train100.jsonl --ids $TIDS --budget 10 --workers 4 --nsearch 40 --fresh --trust -1 --sketch --sketch-budget 4 --learned data/learned_docs_r1.jsonl >> results/pools/r1-train100.log 2>&1
echo finished > results/round1.done
