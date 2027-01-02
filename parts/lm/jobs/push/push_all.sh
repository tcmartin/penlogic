#!/bin/bash
# Push every local no-neural repo into the private GitHub repo tcmartin/nonneural-research,
# one namespace per project: branches as <project>/<branch>, tags as <project>/<tag>.
# Safe to re-run; waits (up to 24 h) for the repo to exist first.
URL=git@github.com:tcmartin/nonneural-research.git
R=/home/trevor/Projects/Research
LOG=$R/nonneural-lm/jobs/push/push.log
end=$(( $(date +%s) + 86400 ))
until timeout 30 git ls-remote "$URL" >/dev/null 2>&1; do
  [ $(date +%s) -ge $end ] && { echo "gave up waiting for $URL $(date -Is)" >> $LOG; notify-send "nonneural push" "gave up waiting for the repo" 2>/dev/null; exit 1; }
  sleep 30
done
echo "repo exists, pushing $(date -Is)" >> $LOG
rc=0
for d in penlogic-math penlogic-code nonneural-icl nonneural-qa nonneural-structure nonneural-visual nonneural-gpu nonneural-continual nonneural-lm/distill; do
  ns=$(basename $d); [ "$d" = nonneural-lm/distill ] && ns=nonneural-lm-distill
  refs=$(git -C $R/$d for-each-ref --format='%(refname)' refs/heads refs/tags | while read r; do
    case $r in refs/heads/*) echo "+$r:refs/heads/$ns/${r#refs/heads/}";; refs/tags/*) echo "$r:refs/tags/$ns/${r#refs/tags/}";; esac; done)
  if timeout 900 git -C $R/$d push "$URL" $refs >> $LOG 2>&1; then echo "OK $d" >> $LOG; else echo "FAIL $d" >> $LOG; rc=1; fi
done
echo "done rc=$rc $(date -Is)" >> $LOG
notify-send "nonneural push" "done rc=$rc" 2>/dev/null
exit $rc
