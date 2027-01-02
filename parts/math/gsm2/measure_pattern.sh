#!/bin/sh
# Precision of a formal2 pattern set on three checks: variants of tune problems (held out
# from pattern design by source), dev-train variants, and the reworded tune/dev-check set.
cd "$(dirname "$0")/.."
P=$1
gsm2/run.sh gsm2/var_formal2.py $P /tmp/claude-1001/s/092890535642/scratchpad/mp_vt.jsonl 0 gsm2/gen_data/var_tune.jsonl | sed 's/^/tune-variants /'
gsm2/run.sh gsm2/var_formal2.py $P /tmp/claude-1001/s/092890535642/scratchpad/mp_vd.jsonl 4000 | sed 's/^/train-variants /'
gsm2/run.sh gsm2/eval_reworded.py formal $P | sed 's/^/reworded /'
