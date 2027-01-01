#!/bin/bash
# Round 2: side inputs combined with the tuned mixer rate, and separate mixer weights when the side input speaks.
cd /home/trevor/Projects/Research/nonneural-icl/bytelm && cargo build --release --bin replay 2>&1 | tail -n 1
cd /home/trevor/Projects/Research/nonneural-icl
D=data/big/val_dump.bin; R=bytelm/target/release/replay; S=data/big; out=results/replays2.txt
: > $out
run() { $R $D "$@" >> $out 2>&1; }
run check=1
for lr in 0.002 0.003; do
  run lr=$lr side=$S/side_exact.bin
  run lr=$lr side=$S/side_exact.bin side=$S/side_fuzzy.bin
  run lr=$lr side=$S/side_exact.bin side=$S/side_fuzzy.bin sidectx=1
done
run lr=0.004 side=$S/side_exact.bin side=$S/side_fuzzy.bin sidectx=1
[ -s $S/side_fuzzy50.bin ] && run lr=0.003 side=$S/side_exact.bin side=$S/side_fuzzy50.bin
echo DONE >> $out
