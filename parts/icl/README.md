# nonneural-icl: in-context learning without a neural network

Tests Trevor's hypothesis that LLM structures such as in-context learning can be had by other means. Read in
this order:

1. `MAP-icl.md`: how ICL works (literature), what our weight readings of Qwen3.5-0.8B and Glimmer 1.5 show, and
   how each mechanism maps to code.
2. `RESULTS.md`: every measured number, with held-out task families and honest caveats.
3. `API.md`: the stable entry points (`icl.api`, version 1.0) for the shared workspace and other callers.
4. `INTEGRATION.md`: which module should call what.

Layout: `icl/` library; `bench/` dev benchmarks (task generators of our own; `/srv/ai/sealed` is never read);
`weights/` static weight readings and the one logged probe; `bytelm/` byte-LM dump/replay and the word-level
induction input (Rust); `results/` raw rows, logs and summaries; `tests/` API contract tests.

Rebuild the word vectors (weights only): `python weights/extract_vectors.py`. Benchmarks: `python -m
bench.words_bench gen|run CONFIG`, `python -m bench.func_bench N`, `python -m bench.seq_bench N`,
`python -m bench.induction_bench N`, `python -m bench.grid_bench N`, `python -m bench.compose_bench N`;
summaries with `python -m bench.analyze words|func|seq`. Byte LM: `bytelm/run_replays.sh`, `run_replays2.sh`.
Heavy jobs were run with `systemd-run --user -p MemoryMax=... -p MemorySwapMax=0 --nice 10`.
