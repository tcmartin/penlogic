#!/bin/bash
# Resume the agent processes frozen while Glimmer loaded: when Glimmer is healthy, or after 15 minutes.
for i in $(seq 180); do curl -s -m 3 127.0.0.1:18031/health | grep -q '"ok"' && break; sleep 5; done
echo "$(date +%T) glimmer: $(curl -s -m 3 127.0.0.1:18031/health)"
xargs -r kill -CONT < /home/trevor/Projects/Research/nonneural-lm/jobs/frozen_pids.txt 2>/dev/null
systemctl --user kill -s SIGCONT nnl-update20g
echo "$(date +%T) resumed $(wc -l < /home/trevor/Projects/Research/nonneural-lm/jobs/frozen_pids.txt) agent processes and the Wikipedia job"
