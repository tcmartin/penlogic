#!/bin/sh
# Collect tune rows (dev-train[5000:5983], never trained on) for three models, in two workers.
# usage: tune_collect.sh OUT.jsonl MAIN.json S0.json S1.json   (GSM2_OPTS must be set)
cd "$(dirname "$0")/.."
out=$1; shift
gsm2/run.sh gsm2/tune.py ${out}.a 5000 5492 "$@" &
p0=$!
gsm2/run.sh gsm2/tune.py ${out}.b 5492 5983 "$@" &
p1=$!
wait $p0; wait $p1
cat ${out}.a ${out}.b > $out && rm -f ${out}.a ${out}.b
echo done > ${out}.done
