#!/bin/bash
# plain-count side tables from growing prefixes of the same text (bits 20), each scored
while systemctl --user is-active -q distill-build; do sleep 30; done
for n in 30m 8m; do
  /home/trevor/Projects/Research/nonneural-lm/distill/target/release/softtab plain /srv/ai/projects/nonneural-lm-data/distill/side/plain${n}_b20.bin 20 /srv/ai/projects/nonneural-lm-data/distill/x${n}.txt 2>> /srv/ai/projects/nonneural-lm-data/distill/side/build.log && /home/trevor/Projects/Research/nonneural-lm/distill/score.sh plain${n}_b20 bytes4 /srv/ai/projects/nonneural-lm-data/distill/side/plain${n}_b20.bin
done
