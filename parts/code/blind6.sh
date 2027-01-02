#!/bin/bash
# Frozen round-6 system (tag code-freeze-6) on blind set 2, scored once.
cd "$(dirname "$0")"
for t in 1 2 3; do
  .venv/bin/python run_eval2.py blind blind results/blind2-freeze6.jsonl --blind /home/trevor/Projects/Research/penlogic-code-blind2/blind_tasks.jsonl --budget 10 --sketch 4 --second --round6 --workers 2 >> results/blind2-freeze6.log 2>&1 && break
done
echo finished > results/blind2-freeze6.done
