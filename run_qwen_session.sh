#!/bin/bash
# One short GPU session: stop the Glimmer stack (only if idle), run Qwen, always restart Glimmer.
# Usage: run_qwen_session.sh BUDGET_SECONDS_PER_BENCH
cd "$(dirname "$0")"
PY=/srv/ai/projects/ecogpt-study/.venv/bin/python
COMPOSE_DIR=$HOME/Projects/muse-glimmer-15-rtx3090-abliterated
BUDGET=${1:-540}
BENCHES=${BENCHES:-"gsm8k math500"}
log() { echo "$(date +%T) $*"; }

util=100
for i in 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1); [ "$u" -lt "$util" ] && util=$u; sleep 1; done
others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -v llama-server | grep -vi -E 'cosmic|ChatGPT|opencode|codex|gnome|Xwayland|firefox|chrome' | wc -l)
if [ "$util" -gt 5 ] || [ "$others" -gt 0 ]; then
  log "GPU busy (util $util%, other compute procs $others); not stopping Glimmer"; exit 3
fi
TRAIN_PID=$(pgrep -f "^[^ ]*python[^ ]* train_gsm.py" | head -1)
[ -n "$TRAIN_PID" ] && kill -STOP $TRAIN_PID && log "paused CPU training $TRAIN_PID"
restart() {
  for i in $(seq 1 240); do
    n=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1>1000' | wc -l)
    [ "$n" = 0 ] && break
    [ $i = 1 ] && log "waiting for another GPU job to finish before restarting Glimmer"
    sleep 15
  done
  log "restarting Glimmer"
  (cd "$COMPOSE_DIR" && docker compose start)
  [ -n "$TRAIN_PID" ] && kill -CONT $TRAIN_PID 2>/dev/null
}
trap restart EXIT
(cd "$COMPOSE_DIR" && docker compose stop)
sleep 20
n=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1>1000' | wc -l)
[ "$n" != 0 ] && { log "another GPU job took the GPU; not running"; exit 4; }
[ "$QUALIFY" = 1 ] && { rm -f qwen_outputs/qual_b1.jsonl qwen_outputs/qual_b4.jsonl; nice -n 10 $PY qwen_baseline.py gsm8k --limit 4 --batch 1 --max-new 64 --out qwen_outputs/qual_b1.jsonl; nice -n 10 $PY qwen_baseline.py gsm8k --limit 4 --batch 4 --max-new 64 --out qwen_outputs/qual_b4.jsonl; }
T0=$(date +%s)
for bench in $BENCHES; do
  left=$(( BUDGET - ($(date +%s) - T0) ))
  [ $left -lt 90 ] && break
  [ -e STOP ] && { log "STOP file found"; break; }
  log "$bench heldout, budget ${left}s"
  $PY qwen_baseline.py $bench --split ${SPLIT:-heldout} --batch 32 --budget $((left - 80)) 2>&1 | grep --line-buffered -E "batch|done|items|budget|Error|error"
done
log "session done"
