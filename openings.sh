#!/bin/bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
trap 'echo "opening comparison exit $?"' EXIT
python -u risk_play.py "$1" "$2" match-split D4 Q16 Q3 D17 | tee match-split.log
test "$(wc -l < match-split.log)" -eq 5
python -u risk_play.py "$1" "$2" match-side D16 Q16 D4 Q4 | tee match-side.log
test "$(wc -l < match-side.log)" -eq 5
