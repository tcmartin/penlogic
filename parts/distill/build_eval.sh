#!/bin/bash
# Build side tables from the teacher chunks present now and score them.
#   build_eval.sh <tag> <bits> <modes...>      e.g. build_eval.sh mid 22 plain soft
D=/srv/ai/projects/nonneural-lm-data/distill
R=/home/trevor/Projects/Research/nonneural-lm/distill
tag=$1; bits=$2; shift 2
for m in "$@"; do
  out=$D/side/${tag}_${m}_b${bits}.bin
  $R/target/release/softtab teacher $out $bits $m $D/x120m.u32 $D/${TDIR:-x120m_teacher} $D/subset64k.u32 $D/vocab_bytes.bin 2>&1 | tail -1 >> $D/side/build.log
  $R/score.sh ${tag}_${m}_b${bits} ${SCORER:-bytes4} $out
done
