#!/bin/bash
# Replay experiments on the WikiText-103 validation dump (dev text only).
# Documents: first 50% warm up the mixer, 50-75% tune, 75-100% test (reported).
cd /home/trevor/Projects/Research/nonneural-icl
D=data/big/val_dump.bin
R=bytelm/target/release/replay
S=data/big
out=results/replays.txt
: > $out
run() { $R $D "$@" >> $out 2>&1; }
run check=1                                   # reproduces bytes3 exactly
run freeze=0.5                                # mixer and APMs frozen after warm-up: no in-document learning
run freeze=0.0                                # never trained
for lr in 0.002 0.003 0.004 0.005 0.008; do run lr=$lr; done
for l2 in 0.0015 0.003 0.015 0.03; do run lr2=$l2; done
for d in 0.009 0.012; do run doclr=$d; done
run fast=0.001 fres=1 fctx=4
run dapm=0.02
run side=$S/side_exact.bin
run side=$S/side_fuzzy.bin
run side=$S/side_exact.bin side=$S/side_fuzzy.bin
run side=$S/side_fuzzy.bin lr=0.004
run side=$S/side_exact.bin side=$S/side_fuzzy.bin lr=0.004
echo DONE >> $out
