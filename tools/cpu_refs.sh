#!/bin/bash
# CPU halves of the qualification comparisons (the agents' own CPU code), one process at a time, bounded.
cd /home/trevor/Projects/Research/nonneural-gpu
run() { systemd-run --user --pipe --wait --collect -q -p MemoryMax=6G -p MemorySwapMax=0 -p OOMScoreAdjust=800 --nice 10 \
          -E PHASE=cpu -E PYTHONPATH=$PWD --working-directory=$PWD /srv/ai/venvs/pytorch/bin/python "$@"; }
run -m tests.test_typed none 2000 2 11
run -m tests.test_typed none 300 3 12
run -m tests.test_grids search none 400 2 train
run -m tests.test_grids search none 400 2 /home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl
run -m tests.test_grids search none 60 3 train
echo "cpu refs done"
