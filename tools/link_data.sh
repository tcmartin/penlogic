#!/bin/bash
# Link each part's untracked data (models, indexes, tables, built binaries, virtualenvs) from the part's
# original folder into parts/<name>, so one checkout runs everything while the data stays outside git.
# Datasets, indexes and blind sets are referenced by path, never committed. Safe to re-run.
#   tools/link_data.sh            link every part
#   tools/link_data.sh --list     show what would be linked
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
R=/home/trevor/Projects/Research
declare -A SRC=(
  [math]=$R/penlogic-math [code]=$R/penlogic-code [icl]=$R/nonneural-icl [qa]=$R/nonneural-qa
  [structure]=$R/nonneural-structure [visual]=$R/nonneural-visual [gpu]=$R/nonneural-gpu
  [continual]=$R/nonneural-continual [lm]=$R/nonneural-lm [distill]=$R/nonneural-lm/distill
  [mechanisms]=$R/nonneural-lm/mechanisms-deep )
# never linked: pinned copies of other parts (the unified tree imports the live part instead), blind sets, caches
SKIP='(^|/)(\.git|__pycache__)(/|$)|blind|^vendor(/|$)|^data/vendor(/|$)|^third_party(/|$)|^(distill|mechanisms-deep|ngram)(/|$)'
EXCL=$(git -C "$ROOT" rev-parse --git-common-dir)/info/exclude
mkdir -p "$(dirname "$EXCL")"; touch "$EXCL"
for name in "${!SRC[@]}"; do
  src=${SRC[$name]}; dst=$ROOT/parts/$name
  [ -d "$src" ] && [ -d "$dst" ] || continue
  { git -C "$src" ls-files --others --ignored --exclude-standard --directory; git -C "$src" ls-files --others --exclude-standard --directory; } \
    | sed 's|/$||' | sort -u | grep -Ev "$SKIP" | while read -r p; do
      [ -e "$dst/$p" ] || [ -L "$dst/$p" ] && continue
      if [ "$1" = --list ]; then echo "$name/$p"; continue; fi
      mkdir -p "$dst/$(dirname "$p")"; ln -s "$src/$p" "$dst/$p"
      grep -qxF "/parts/$name/$p" "$EXCL" || echo "/parts/$name/$p" >> "$EXCL"
    done
done
[ "$1" = --list ] || echo "linked; git status should show nothing new under parts/"
