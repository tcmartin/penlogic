#!/bin/bash
# Waits until the HF account in ~/.cache/huggingface/token can read the gated LTX-2.5 repo
# (someone must accept the terms at https://huggingface.co/Lightricks/LTX-2.5), then fetches only the video VAE.
for i in $(seq 1 432); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -I -L -H "Authorization: Bearer $(cat ~/.cache/huggingface/token)" https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-video-vae-bf16.safetensors)
  echo "$(date -Is) $code"
  if [ "$code" = 200 ]; then
    nice -n 10 /home/trevor/anaconda3/envs/cool/bin/huggingface-cli download Lightricks/LTX-2.5 vae/ltx-2.5-video-vae-bf16.safetensors README.md --local-dir /media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/models/LTX-2.5 && echo LTX25_VAE_DONE && exit 0
  fi
  sleep 600
done
echo GAVE_UP
