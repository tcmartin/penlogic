#!/bin/bash
# ExecStopPost of gpud.service: notify on anything but a clean stop (systemd sets SERVICE_RESULT, EXIT_CODE, EXIT_STATUS).
HERE=/home/trevor/Projects/Research/nonneural-gpu
[ "$SERVICE_RESULT" = success ] && exit 0
[ "$EXIT_CODE" = exited ] && [ "$EXIT_STATUS" = 75 ] && exit 0      # gpu_run gave up waiting for room: not a failure
msg="gpud stopped: result=$SERVICE_RESULT code=$EXIT_CODE status=$EXIT_STATUS (systemd restarts it with backoff)"
mkdir -p $HERE/var
printf '%s\tgpud unit failure\t%s\n' "$(date -Is)" "$msg" >> $HERE/var/notifications.log
gdbus call --session --dest org.freedesktop.Notifications --object-path /org/freedesktop/Notifications \
  --method org.freedesktop.Notifications.Notify gpud 0 "" "gpud failed" "$msg" "[]" "{}" 15000 >/dev/null 2>&1 || true
exit 0
