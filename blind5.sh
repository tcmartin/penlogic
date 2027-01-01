#!/bin/bash
# Frozen round-5 system (tag code-freeze-5) on the one-time blind set, scored once.
# The blind file is read only by the solver processes; only the summary lines are reported.
cd "$(dirname "$0")"
for t in 1 2 3; do
  .venv/bin/python run_eval2.py blind blind results/blind5.jsonl --blind /home/trevor/Projects/Research/penlogic-code-blind/blind_tasks.jsonl --budget 10 --sketch 4 --second --round5 --workers 2 >> results/blind5.log 2>&1 && break
done
echo finished > results/blind5.done
