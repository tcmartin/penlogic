#!/bin/sh
# Check that batched (left-padded) generation matches one-at-a-time generation.
set -e
cd "$(dirname "$0")"
PY=/srv/ai/projects/ecogpt-study/.venv/bin/python
rm -f qwen_outputs/qual_b1.jsonl qwen_outputs/qual_b8.jsonl
nice -n 10 $PY qwen_baseline.py gsm8k --limit 8 --batch 1 --max-new 256 --out qwen_outputs/qual_b1.jsonl
nice -n 10 $PY qwen_baseline.py gsm8k --limit 8 --batch 8 --max-new 256 --out qwen_outputs/qual_b8.jsonl
nice -n 10 $PY qwen_baseline.py math500 --limit 64 --batch 64 --max-new 1024 --out qwen_outputs/qual_tp.jsonl
