#!/bin/bash
# Log every new GPU compute process (pid, MB, command line, cgroup) once; read-only; stops after 12 h.
OUT=/home/trevor/Projects/Research/nonneural-lm/jobs/gpu-watch/new-gpu-procs.log
declare -A seen
end=$(( $(date +%s) + 43200 ))
while [ $(date +%s) -lt $end ]; do
  while IFS=, read -r pid mb; do
    pid=${pid// /}; mb=${mb// /}
    [ -z "$pid" ] && continue
    if [ -z "${seen[$pid]}" ]; then
      seen[$pid]=1
      cmd=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | cut -c1-300)
      ppid=$(awk '{print $4}' /proc/$pid/stat 2>/dev/null)
      pcmd=$(tr '\0' ' ' < /proc/$ppid/cmdline 2>/dev/null | cut -c1-200)
      cg=$(cut -c1-200 /proc/$pid/cgroup 2>/dev/null | tail -1)
      echo -e "$(date +%T)\t$pid\t${mb}MB\t$cmd\tparent=$ppid $pcmd\t$cg" >> $OUT
    fi
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
  sleep 0.3
done
