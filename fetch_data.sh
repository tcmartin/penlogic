#!/bin/sh
# Download the two benchmarks at pinned Hugging Face revisions and check SHA256 sums.
set -e
cd "$(dirname "$0")/data"
curl -sSfL -o math500_test.jsonl https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl
curl -sSfL -o gsm8k_test.parquet https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet
curl -sSfL -o gsm8k_train.parquet https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet
sha256sum -c ../data.sha256
