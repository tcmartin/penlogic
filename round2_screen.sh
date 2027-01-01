#!/bin/bash
# Round 2, step 1: screen one window per 64-window block of each pool (teacher on training text only).
while systemctl --user is-active -q distill-teacher; do sleep 20; done
for p in wiki:/srv/ai/projects/nonneural-lm-data/distill/x120m.u32 gsm:/srv/ai/projects/nonneural-lm-data/distill/pool/math_gsm.u32 rs:/srv/ai/projects/nonneural-lm-data/distill/pool/code_rs.u32 py:/srv/ai/projects/nonneural-lm-data/distill/pool/code_py.u32; do
  n=${p%%:*}; tok=${p#*:}
  TOK=$tok OUT=/srv/ai/projects/nonneural-lm-data/distill/r2/screen_$n SUBSET=/srv/ai/projects/nonneural-lm-data/distill/subset_mix.u32 WINLIST=/srv/ai/projects/nonneural-lm-data/distill/r2/screen_$n.txt CH=1 /home/trevor/Projects/Research/nonneural-lm/distill/run_teacher2.sh
done
