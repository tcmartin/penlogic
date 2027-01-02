#!/bin/bash
cd /home/trevor/Projects/Research/nonneural-gpu
run() { systemd-run --user --pipe --wait --collect -q -p MemoryMax=6G -p MemorySwapMax=0 -p OOMScoreAdjust=800 --nice 10 \
          -E PHASE=cpu -E PYTHONPATH=$PWD --working-directory=$PWD /srv/ai/venvs/pytorch/bin/python "$@"; }
run -m tests.test_typed none 1000 3 13
run -m tests.test_grids search none 200 3 /home/trevor/Projects/Research/penlogic/arc/gen/data/train-s0.jsonl
echo "cpu refs2 done"
