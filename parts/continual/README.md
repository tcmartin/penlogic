# nonneural-continual: in-context learning that turns into lasting, non-forgetting improvements

Part of Trevor's no-neural system. The icl library (nonneural-icl) fits a program per question and forgets it;
this repo keeps every episode, consolidates what recurs into a versioned library and learned weights while the
system "sleeps", and only commits a new version when a replay of old episodes from every earlier domain shows
nothing got worse.

Read in this order:
1. `MAP-continual.md`: the whole design on one page (complementary learning systems, DreamCoder-style library
   learning, sufficient-statistic weights, the replay gate) and its current status.
2. `RESULTS.md`: every measured number (dev stream, weight streams, the blind stream), with caveats.
3. `CONTRACT.md`: the stream interface (`ContinualSystem.observe / add_dev / sleep / solve`).
4. `INTEGRATION.md`: how the parser, ARC solver, workspace router and astra's weights can use the same store.

Layout: `continual/` (store.py fast system, library.py entries and versions, consolidate.py mining /
anti-unification / lifting / priors, weights.py sufficient-statistic learners + checker, engine.py icl wake,
api.py the loop and the gate); `bench/` (dev_stream.py, weights_stream.py, analyze.py); `data/dev_stream.jsonl`;
`runs/` (not committed: workdirs and rows); `vendor/icl-b541d14` (not committed: `git archive` of nonneural-icl
at b541d14 with its data files linked; recreate with the command in engine.py's docstring).

Run the dev stream:
`python ../nonneural-continual-blind/stream1/score.py . MODE runs/X/MODE --stream data/dev_stream.jsonl`
(MODE = baseline | library | weights | full), then `python -m bench.analyze runs/X MODE`.
Weight streams: `python -m bench.weights_stream A|A2|B runs/weights`.
Heavy jobs ran under `systemd-run --user -p MemoryMax=6G -p MemorySwapMax=0 -p OOMScoreAdjust=800 --nice 10`.
