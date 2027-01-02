#!/bin/bash
# gpud as a standing user service with socket activation (transient units: nothing is written to
# ~/.config; `stop` removes them, and they don't survive a reboot; see README for making them permanent).
#
#   tools/gpud_service.sh start    socket gpud.socket listens; the first client connection starts gpud.service,
#                                  which launches through gpu_run.sh (waits for room beside Glimmer, reserves
#                                  NEED_MB = pool + CUDA context); gpud exits after 10 idle minutes and the
#                                  socket starts it again on the next connection
#   tools/gpud_service.sh stop | status
#
# Restart on failure with backoff (15 s doubling to 15 min); gpu_run.sh giving up after 2 h (exit 75) is not a
# failure (the next connection retries). Every stop that isn't a success runs tools/gpud_stopped.sh, which sends
# a desktop notification and appends to var/notifications.log.
set -e
HERE=/home/trevor/Projects/Research/nonneural-gpu
NEED=${GPUD_BUDGET_MB:-600}
SOCK=/run/user/$(id -u)/nonneural-gpu/gpud.sock
case "$1" in
start)
  mkdir -p "$(dirname $SOCK)"; chmod 700 "$(dirname $SOCK)"
  rm -f "$SOCK"
  systemd-run --user --unit=gpud --description="gpud shared GPU service (no-neural system)" \
    --socket-property=ListenStream=$SOCK --socket-property=SocketMode=0600 --socket-property=Backlog=64 \
    -p Restart=on-failure -p RestartSec=15s -p RestartSteps=6 -p RestartMaxDelaySec=15min \
    -p SuccessExitStatus=75 -p StartLimitIntervalSec=0 \
    -p MemoryMax=6G -p MemorySwapMax=1G -p OOMScoreAdjust=500 -p Nice=5 \
    -p "ExecStopPost=$HERE/tools/gpud_stopped.sh" \
    --setenv=PYTHONPATH=$HERE --setenv=PYTHONUNBUFFERED=1 --setenv=GPUD_BUDGET_MB=$NEED --working-directory=$HERE \
    /home/trevor/Projects/Research/nonneural-lm/jobs/gpu_run.sh $NEED --self-guarded gpud \
    /srv/ai/venvs/pytorch/bin/python -m gpud.server --budget-mb $NEED --idle-exit 600 --socket $SOCK
  systemctl --user status gpud.socket --no-pager | head -4 ;;
stop)
  systemctl --user stop gpud.socket gpud.service 2>/dev/null || true
  systemctl --user reset-failed gpud.service gpud.socket 2>/dev/null || true ;;
status)
  systemctl --user status gpud.socket gpud.service --no-pager 2>&1 | head -20
  cat $SOCK.status.json 2>/dev/null; echo ;;
*) echo "usage: $0 start|stop|status"; exit 64 ;;
esac
