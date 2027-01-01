#!/bin/bash
# Export nonneural-icl at tag icl-freeze-1 (read-only: git archive, the repo is not touched) into ws/icl-pinned,
# with its untracked data/ (word vectors read from weights) linked from the live repo.
set -e
cd "$(dirname "$0")"
SRC=/home/trevor/Projects/Research/nonneural-icl
rm -rf icl-pinned && mkdir icl-pinned
git -C $SRC archive icl-freeze-1 | tar -x -C icl-pinned
for f in $SRC/data/*; do [ -e icl-pinned/data/$(basename $f) ] || ln -s $f icl-pinned/data/; done
git -C $SRC rev-parse "icl-freeze-1^{commit}" > icl-pinned/COMMIT
echo pinned $(cat icl-pinned/COMMIT)
