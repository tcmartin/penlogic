#!/bin/bash
# Score the frozen system on held-out (run once, after the freeze commit).
cd /home/trevor/Projects/Research/penlogic-code
git rev-parse HEAD > results/heldout-commit.txt
git status --short >> results/heldout-commit.txt
for b in mbpp humaneval; do
  nice -n 10 python3.12 run_eval.py $b heldout results/heldout-$b.jsonl --budget 10 --workers 3 > results/heldout-$b.log 2>&1
done
# component ablation on the same frozen code (reported, never used for tuning)
for b in mbpp humaneval; do
  nice -n 10 python3.12 run_eval.py $b heldout results/heldout-$b-noretrieval.jsonl --budget 10 --workers 3 --no-retrieval > results/heldout-$b-noretrieval.log 2>&1
done
