cd /home/trevor/Projects/Research/penlogic/public
set -o pipefail
timeout 180 env OPENBLAS_NUM_THREADS=1 python -u probe_verbs.py /srv/ai/models/qwen4*/UD-IQ4_XS/*00001*.gguf /srv/ai/models/muse-glimmer*/Muse*.gguf | tee ../verb_probe.log && test -s ../Muse.json && test -s ../Qwen4.json && echo complete || echo 'Failed or incomplete'
