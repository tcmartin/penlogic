#!/bin/sh
# Early-update training with a 10x smaller step, one epoch, then the same dev-check[0:500] check.
cd "$(dirname "$0")/.."
R=gsm2/results; W=gsm2/weights
gsm2/run.sh gsm2/stepper_laso.py $W/s11_full.json.gz $W/lasoS_s0.json.gz 0 5000 0 2 0.005 > $R/lasoS_s0.log 2>&1 &
gsm2/run.sh gsm2/stepper_laso.py $W/s11_full.json.gz $W/lasoS_s1.json.gz 0 5000 1 2 0.005 > $R/lasoS_s1.log 2>&1 &
wait
.venv/bin/python gsm2/avg_models.py $W/lasoS.json.gz $W/lasoS_s0.json.gz $W/lasoS_s1.json.gz
gsm2/run.sh gsm2/stepper_eval.py $W/lasoS.json.gz check 0 500 $R/e11_lasoS_check500.json 0 > $R/e11_lasoS.log 2>&1
echo done
