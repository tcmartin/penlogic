#!/bin/sh
# usage: curve.sh N EPOCHS [extra]  -> trains on dev-train[0:N] and scores dev-check[0:500]
cd "$(dirname "$0")/.."
N=$1; E=$2; X=$3
gsm2/run.sh gsm2/stepper_train.py gsm2/weights/step_r1_$N$X.json.gz $E 0 $N $( [ -n "$X" ] && echo gsm2/gen_data/reword_train.jsonl ) > gsm2/results/st_r1_$N$X.log 2>&1
gsm2/run.sh gsm2/stepper_eval.py gsm2/weights/step_r1_$N$X.json.gz check 0 500 gsm2/results/st_r1_$N${X}_check500.json 0 >> gsm2/results/st_r1_$N$X.log 2>&1
