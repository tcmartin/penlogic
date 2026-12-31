#!/bin/bash
cd /home/trevor/Projects/Research/penlogic-code
nice -n 10 /srv/ai/projects/nonneural-visual/.venv312/bin/python -P deep_qwen4.py > results/deep-qwen4.log 2>&1 || exit 1
for t in deep-moe deep-attn deep-both; do nice -n 10 /srv/ai/projects/nonneural-visual/.venv312/bin/python -P embed_gguf.py eval $t >> results/deep-qwen4.log 2>&1; done
