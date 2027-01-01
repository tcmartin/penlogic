#!/bin/bash
# Usage: ws/pin_ext.sh NAME REPO TAG [PATH...] -- export REPO at TAG into ws/ext/NAME (git archive: the repo is only read),
# then link every file the export lacks (untracked models, indexes, built binaries) from the live repo.
set -e
cd "$(dirname "$0")"
NAME=$1; SRC=$2; TAG=$3; shift 3; PATHS="$*"; DST=ext/$NAME
mkdir -p ext && rm -rf "$DST" && mkdir -p "$DST"
git -C "$SRC" archive "$TAG" $PATHS | tar -x -C "$DST"
( cd "$SRC" && find ${PATHS:-.} -path ./.git -prune -o \( -type f -o -type l \) -print | sed "s|^\([^.]\)|./\1|" ) | while read -r f; do
  [ -e "$DST/$f" ] || [ -L "$DST/$f" ] || { mkdir -p "$DST/$(dirname "$f")"; ln -s "$SRC/${f#./}" "$DST/$f"; }
done
git -C "$SRC" rev-parse "$TAG^{commit}" > "$DST/COMMIT"
echo "pinned $NAME at $(cat $DST/COMMIT)"
