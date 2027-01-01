#!/bin/bash
# Round 2 teacher: all of GSM8K train, then Rust, then Python (training pools only), resumable by chunk.
TOK=/srv/ai/projects/nonneural-lm-data/distill/pool/math_gsm.u32 OUT=/srv/ai/projects/nonneural-lm-data/distill/r2/t_gsm SUBSET=/srv/ai/projects/nonneural-lm-data/distill/subset_mix.u32 CH=64 /home/trevor/Projects/Research/nonneural-lm/distill/run_teacher2.sh
TOK=/srv/ai/projects/nonneural-lm-data/distill/pool/code_rs.u32 OUT=/srv/ai/projects/nonneural-lm-data/distill/r2/t_rs SUBSET=/srv/ai/projects/nonneural-lm-data/distill/subset_mix.u32 CH=64 WINLIST=/srv/ai/projects/nonneural-lm-data/distill/r2/list_rs.txt /home/trevor/Projects/Research/nonneural-lm/distill/run_teacher2.sh
TOK=/srv/ai/projects/nonneural-lm-data/distill/pool/code_py.u32 OUT=/srv/ai/projects/nonneural-lm-data/distill/r2/t_py SUBSET=/srv/ai/projects/nonneural-lm-data/distill/subset_mix.u32 CH=64 /home/trevor/Projects/Research/nonneural-lm/distill/run_teacher2.sh
