#!/bin/bash
# Score one configuration with the exact update20g.sh protocol (bytes3 options, WikiText-103 validation as
# mixer warmup, the whole fresh December-2026 Wikipedia file as the held-out set).
#   score.sh <name> <bytes3p|bytes4> [side_table.bin] [extra key=value]
cd /home/trevor/Projects/Research/nonneural-lm
name=$1; bin=$2; side=$3; shift 3
O="d1=0.75 d2=0.9 d3=0.97 maxk=64 lr=0.006"
T=/srv/ai/projects/nonneural-lm-data/tables_wiki20g.bin
R=distill/results
B=distill/target/release/$bin   # bytes3p = bytes3 with a one-sweep prefetch of the table slots (same numbers)
start=$(date +%s)
if [ -n "$side" ] && [ "$side" != none ]; then export SIDE=$side SIDES=$side; fi
$B data/wikitext103/train.txt $T ${WARM:-data/wikitext103/validation.txt} ${EVAL:-data/fresh/wiki-2026-12.txt} ${DUMP:--} $O "$@" > $R/$name.out 2> $R/$name.err
echo "$name $(cat $R/$name.out) | solo $(grep solo $R/$name.err | sed 's/.*: //') | eval=$(basename ${EVAL:-fresh}) side=$(echo ${side:-none} | tr , "\n" | xargs -n1 basename | tr "\n" +) $* | $(( $(date +%s) - start ))s" | tee -a $R/scores.txt
