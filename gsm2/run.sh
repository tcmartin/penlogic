#!/bin/sh
# Run a command under the machine's memory and priority limits.
cd "$(dirname "$0")/.."
exec systemd-run --user --quiet --wait --pipe -p MemoryMax=4G -p MemorySwapMax=1G -p OOMScoreAdjust=800 -p Nice=15 --collect --setenv=GSM2_OPTS="${GSM2_OPTS:-}" \
  --working-directory="$PWD" "$PWD/.venv/bin/python" "$@"
