#!/bin/bash
# GPU halves of every qualification (CPU references must be cached first: tools/cpu_refs*.sh, PHASE=cpu runs).
# The client side is light; it runs niced. Output: results/qualify.jsonl and this log.
cd /home/trevor/Projects/Research/nonneural-gpu
S=/run/user/1001/nonneural-gpu/gpud.sock
py() { PHASE=gpu PYTHONPATH=$PWD nice -n 10 /srv/ai/venvs/pytorch/bin/python "$@"; echo "== exit $? : $*"; }
py -m tests.test_linalg $S | tail -3
py -m tests.test_grids ops $S | tail -1
py -m tests.test_typed $S 2000 2 11 | tail -2
py -m tests.test_typed $S 300 3 12 | tail -2
py -m tests.test_typed $S 1000 3 13 | tail -2
py -m tests.test_grids search $S 400 2 train | tail -2
py -m tests.test_grids search $S 400 2 /home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl | tail -2
py -m tests.test_grids search $S 60 3 train | tail -2
py -m tests.test_grids search $S 200 3 /home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl | tail -2
py tools/qualify_linalg.py $S | tail -12
py -m tests.test_games $S 4096 200 | tail -1
py -m tests.test_text $S 8 | tail -6
echo "qualify_all done"
