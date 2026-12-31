#!/bin/bash
cd /home/trevor/Projects/Research/penlogic-code
P=/srv/ai/projects/nonneural-visual/.venv312/bin/python
for spec in "/srv/ai/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf token_embd.weight q4-embd" "/srv/ai/models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf output.weight q4-out" "/srv/ai/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf token_embd.weight mg-embd" "/srv/ai/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf output.weight mg-out"; do
  set -- $spec
  nice -n 10 $P embed_gguf.py build $1 $2 $3 && nice -n 10 $P embed_gguf.py eval $3
done
