#!/bin/bash
CLI=/home/trevor/anaconda3/envs/cool/bin/huggingface-cli
nice -n 10 $CLI download Lightricks/LTX-2 vae/config.json vae/diffusion_pytorch_model.safetensors README.md --local-dir /media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/models/LTX-2 && echo LTX2_VAE_DONE
nice -n 10 $CLI download Tongyi-MAI/Z-Image-Turbo --local-dir /srv/ai/models/Z-Image-Turbo && echo ZIMAGE_DONE
