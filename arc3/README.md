# Code-only ARC-AGI-3 agent

No neural network runs at play time. The agent (`agent.py`, with reference-pattern solvers in
`patterns.py`) sees only frames, legal actions, level counts and game state. `ARC3-MAP.md`
describes its parts and the failure taxonomy.

## Split

`split.json` was committed before any new code played a game (commit cee4b58). A game is held
out when `sha256("arc3-split-v1:" + base_id)` read as a fraction of 2^256 is below 0.4. That
holds out 11 of the 25 public games:

- development (14): ar25 cn04 dc22 ft09 g50t ka59 lf52 ls20 sb26 sc25 sk48 tn36 tr87 tu93
- held out (11): bp35 cd82 lp85 m0r0 r11l re86 s5i5 sp80 su15 vc33 wa30

`guard.py` refuses held-out games unless `ARC3_HELDOUT_RUN=frozen` is set. The development
tools (`playtool.py`, `dbg.py`) only accept development games.

## Budget and scoring

Each level gets 5 x its human baseline actions (from the game metadata), counting resets and
failed attempts. When a level's budget runs out the game ends. `run.py` reports levels cleared,
wins, and the RHAE-style score from the ARC Prize methodology: per level
min(1.15, (baseline / actions)^2), weighted by level number and capped by the weighted share of
levels completed. These are local numbers, not official scores.

## Development loop

```sh
cd arc3
../../blind/env/bin/python cv.py OUT                 # development games, seeds 0-4: dev and unseen-game levels
../../blind/env/bin/python gate.py OUT/dev_s0 OUT/dev_s1 OUT/dev_s2 OUT/dev_s3 OUT/dev_s4  # no game below golden.json
../../blind/env/bin/python test_priors.py            # synthetic checks for priors.RegionMatch
../../blind/env/bin/python synth_eval.py OUT.jsonl --families cross,actuator,rowcol,rotkey,select   # synthetic games
```

`cv.py` is the main measurement since round 3. The development games are split into seven folds
of two. Each game is played once with everything on (development levels) and once with every
mechanism switched off whose design games (`design_log.json`) share its fold (unseen-game
levels). A new mechanism must name the games looked at while it was designed. `golden.json` holds
the freeze-2 development levels (62 over seeds 0-4).

## Held-out run (reviewer only, on the frozen tag)

```sh
cd /home/trevor/Projects/Research/penlogic/public
git checkout arc3-freeze-4
cd arc3
for s in 0 1 2; do
  systemd-run --user --unit=arc3-heldout4-s$s --collect --wait -p MemoryMax=4G -p MemorySwapMax=1G \
    -p OOMScoreAdjust=800 -p Nice=10 --working-directory=$PWD \
    -E ARC3_HELDOUT_RUN=frozen -E OPENBLAS_NUM_THREADS=1 -E OMP_NUM_THREADS=1 \
    ../../blind/env/bin/python run.py ../../blind/arc3-heldout-freeze4-s$s --games held --seed $s
done
journalctl --user -u 'arc3-heldout4-*' --no-pager | grep -E "levels|SUMMARY|\.py|split"
```

Each run prints the file hashes first (now including `patterns.py`, `priors.py` and
`learned_targets.json`), so the reviewer can check
they match the tag. `arc3-freeze-1` was run on the held-out games once (3, 5 and 4 levels over
seeds 0-2); its command is the same with `arc3-freeze-1` and `freeze1` in the names.
