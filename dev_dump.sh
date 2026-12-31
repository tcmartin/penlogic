#!/bin/bash
cd /home/trevor/Projects/Research/penlogic-code
nice -n 10 python3.12 run_eval.py mbpp dev results/dev-mbpp-v4.jsonl --budget 10 --workers 3 --dump > results/dev-mbpp-v4.log 2>&1
nice -n 10 python3.12 run_eval.py humaneval dev results/dev-he-v4.jsonl --budget 10 --workers 3 --dump > results/dev-he-v4.log 2>&1
