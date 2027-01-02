#!/bin/bash
cd /home/trevor/Projects/Research/penlogic-code
nice -n 10 python3.12 run_eval.py mbpp heldout results/heldout-mbpp-noretrieval-b.jsonl --budget 10 --workers 1 --no-retrieval --ids 396,397,399,400,401,404,406,410,412,418,419,425,429,430,431,432,439,440,441,443,444,446,452,453,460,461,464,471,472,474,475,476,477,478 > results/heldout-mbpp-noretrieval-b.log 2>&1
nice -n 10 python3.12 run_eval.py humaneval heldout results/heldout-humaneval-noretrieval.jsonl --budget 10 --workers 1 --no-retrieval > results/heldout-humaneval-noretrieval.log 2>&1
