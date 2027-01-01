# ARC-AGI-3 agent: design map

This is the working map of the code-only agent in `agent.py` and `patterns.py`. Update it whenever
a part changes. The agent sees only frames, legal actions, level counts and game state. Nothing
here reads game source, and nothing is tuned on held-out games (`split.json`).

## Versions

- **arc3-freeze-1** (held-out run done): the agent from commit 116d1e8. Development, seeds 0-4:
  21 levels (ls20 5, tu93 10, lf52 4, cn04 2). Held-out, seeds 0-2: 3, 5 and 4 levels of 82.
- **arc3-candidate-2** (not frozen): shape-based motion, avatar re-learning, undo keys, a click
  memory and novelty-based credit. Re-measured on the current machine it clears 23 levels
  (sc25 4, tn36 4 added) but loses cn04 (2 -> 0) and lf52 (4 -> 0), so it failed the gate.
- **arc3-freeze-4** (frozen for the next held-out run): round 4. Development, seeds 0-4: 69
  levels, unseen-game levels 29. Synthetic round-4 families: lights 84/90, cross 65/83 and
  actuator about 70/81 (all 0 or 34 in freeze-3); held-out round-4 families barely move.
- **arc3-freeze-3** (held-out run by the reviewer): see "Round 3" below. Development,
  seeds 0-4: 67 levels, unseen-game levels 27 (freeze-2: 62 and 27). Synthetic games: 584 of
  1080 levels (freeze-2 core: 233); held-out synthetic families 130 (freeze-2 core: 22).
- **arc3-freeze-2** (held-out run done: 3, 4 and 3 levels): candidate-2 with the two regressions
  fixed, plus new mechanisms: docking with turns, scaled-picture constraints, slot filling,
  control selection, deadly colours and key/lock indicator matching. Development, seeds 0-4:
  62 levels (12-13 of 101 per seed), 7-8 of 14 games with a level, no wins, mean local score
  about 0.054 per seed (freeze-1: about 0.005). Per game over five seeds: ft09 20, sb26 10,
  tu93 10, cn04 5, lf52 5, ls20 5, sc25 4, tn36 3. Passes the golden gate. Control selection,
  deadly colours and indicator matching did not change any development result; they are kept
  because they are general and switch on only in the situations they describe.

## Round 3: generalisation is measured inside development

Freeze-2 tripled development levels (21 -> 62) but held-out levels did not move (3/5/4 -> 3/4/3
over seeds 0-2). The new mechanisms solved the games they were built while looking at and
nothing else. Round 3 therefore measures every mechanism only on games it was not built on.

**Folds.** The 14 development games are sorted by `sha256("arc3-cv-v1:" + game)` and taken two at
a time: (tu93, cn04) (sk48, ft09) (lf52, g50t) (ka59, sc25) (tn36, sb26) (ar25, ls20) (dc22, tr87).

**Design log.** `design_log.json` lists, for every switchable mechanism, the development games
looked at while designing or tuning it, and the parameters that switch it off. The core
(perception, motion, graph explorer, planner, credit, exact-fit targets, undo keys, click memory)
was built over rounds 1-2 while looking at all 14 games. It cannot be switched off, so it is the
common base of every fold and is not credited to any mechanism.

**Unseen-game levels** (`cv.py`, the main metric). Each game is played with every mechanism
whose design games share its fold switched off. The sum over games and seeds is the score.
Development levels (everything on) are secondary. `gate.py` still guards development levels.

| Version | Development levels (5 seeds) | Unseen-game levels (5 seeds) |
|---|---|---|
| freeze-2 | 62 | 27 |
| round-3 candidate 1 (strict volatile rows, reset economy, solution replay, RegionMatch) | 63 | 28 |
| candidate 2 (+ shape coincidence) | 68 | 28 |
| candidate 3 (+ timer deaths, area curiosity) | 68 | 28 |
| candidate 7 (+ fixes found on synthetic games) | 67 | 27 |
| **freeze-3** (+ learned walk targets, online effect model) | 67 | 27 |
| round-4 candidate a (+ click model, multi-push, mirror planning, value-iteration fallback) | 57 | 22 |
| **freeze-4** (candidate a with the click model gated and mirror planning off) | 69 | 29 |

Round 4, honest reading: the first candidate lost 10 development levels. The click model
fired on sc25's panels and used up its budget (sc25 4 -> 0), and mirror planning cost ar25
all five levels. Freeze-4 gates the click model: no planning in games where keys move an
avatar, and no multi-click plan until the fitted stencil has predicted a click correctly.
Mirror planning is off. With that, sc25 rises to 6 levels (unseen: sc25's fold has no
mechanism built on it in round 4), giving 29 unseen-game levels, up from 27. It is a small gain
on one game.

Honest reading: nothing added in round 3 raised unseen-game levels on the development games.
The development gain over freeze-2 (62 -> 67) is ar25, which shape coincidence was designed on.
The synthetic held-out families, by contrast, rose from 22 to 130 levels (20 games each) with
the same changes; see below. Freeze-3 passes the gate against freeze-2 (no game lower).

In freeze-2 every new mechanism counts for nothing: MiniMap (ft09), SlotFill (sb26) and docking
(cn04) are the only sources of their levels, and the other freeze-2 mechanisms changed no result.
The 27 unseen levels all come from the core.

## Round 3, part 2: synthetic games for training and testing

`synth.py` generates ARC-3-style games with hidden rules: shuffled keys, random colours, random
cell sizes, several levels that get harder. Twelve families: keyboard games (maze, keydoor,
push, switch, coins, energy, hazard, mirror, mixed) and click games (toggle: copy a reference
picture; lights: clicks flip a cross; odd: press the odd one out). Each level's baseline is the
shortest solution found by search (times 1.3, plus 2), so the usual 5x budget applies.
`synth_eval.py` plays the agent on them in parallel.

**Family split, fixed before any tuning.** Families used to find failures and tune: maze,
keydoor, push, coins, energy, hazard, mirror, toggle, odd. Held-out families, never traced or
looked at: switch, lights, mixed. Every change is judged on the held-out families and on the
unseen development games (folds above), not on the families that motivated it.

**GPU.** `gpu_synth.py` steps thousands of keyboard games as tensor operations. Measured on
4096 games x 100 steps, with 64x64 rendering: 6,165 game-steps/s on one CPU thread and 177,541
on the GPU (29x), using 185 MB of GPU memory. The code agent itself runs at about 100 steps/s
per process, so for the agent the game is never the bottleneck. `gpu_learn.py` uses the batched
games for self-play: it learns, by Monte-Carlo regression over thousands of parallel games, which
thing to walk to next from colour-free features (rarity rank, number of same-coloured objects,
what happened when it was touched before, distance). The weights feed `learned_targets` in the
agent (off unless it helps on held-out families and unseen development games).

### Round 3 results on synthetic games

All rows play the same 240 games (20 per family, seeds 0-19, 1080 levels).

| Version | All families | Held-out families (switch + mixed; lights) |
|---|---|---|
| freeze-2 core (candidate 3 code) | 233 | 22; 0 |
| + standing on targets, gapped grids in RegionMatch | 451 | 106; 0 |
| + pushing, revisit, floor from the ring | 490 | 103; 0 |
| + forgetting refused steps after a touch | 573 | 118; 0 |
| + strict exact-fit targets | 562 | 112; 0 |
| + learned walk targets (self-play weights) | 554 | 128; 0 |
| + online effect model (freeze-3) | 584 | 130; 0 |

Larger held-out checks (40 games per family, same games within each column):

| Setting | switch + mixed, seeds 900-939 | switch + mixed + lights, seeds 500-539 |
|---|---|---|
| without learned targets or effect model | 214 | 235 |
| learned targets (CPU self-play weights) | 244 | 241 |
| learned targets + effect model (freeze-3) | 260 | 244 |
| same, weights from the GPU run instead | 257 | — |
| strict exact-fit targets off | — | 214 |
| cross-game option memory (self-trained) instead of learned targets | — | 234 |

No version solves a single lights level: clicks that flip a cross need a model of what a click
does to other cells, which the agent does not have yet.

Self-play runs: CPU, 25 rounds x 160 games (about 80 minutes); GPU, 60 rounds x 1024 games
(58 minutes, most of it spent generating layouts on the CPU). The two weight sets agree in sign
on the strong features (prefer colours not touched yet; after a pick-up, go on; two-object
colours) and score the same on held-out families.

## Round 4: real mechanics behind the unseen-fold failures

Freeze-3 scores unseen-fold levels only in lf52, ls20, sc25, tn36 and tu93 (27 over five seeds).
The mechanics that stop it, game by game, from traces and first frames:

| Game | What the level needs | Mechanic class |
|---|---|---|
| ft09 | toggle tiles to satisfy 3x3 neighbourhood pictures; level 5: tiles that flip their four neighbours | clicks that change other cells (cross stencil), reference matching |
| tn36 | click-only; buttons under a checkerboard move a figure; a target shape is shown below | click actuators (remote effects), programs of button presses |
| lf52 | a board of pegs; clicking pegs and places; level 2+ needs a world change | clicks that affect other cells (peg removal), combinatorial search |
| sb26 | fill slots from a palette in the order of a reference row | pick-and-place clicks, reference matching |
| sk48 | a gripper on a rail sorts coloured blocks to match a reference row; undo key | keyboard editing towards a reference, multi-object ordering |
| tr87 | keyboard cursor edits a row of symbols to translate a query through a rule table | keyboard editing, learned translation table |
| sc25 | keys and clicks; a figure turns while moving; patterned panels | objects that turn, click actuators |
| ar25 | move a piece so its mirror image covers an outline | mirror companion, blocked separately |
| ka59, cn04 | click selects which piece moves; pieces go into holes or dock by pins | selection by click, placing shapes in holes |
| ls20 | a rotator turns the key shown in the corner; the lock opens only when they match; energy refills | counters and indicators, rotation state, refills |
| g50t | maze with a gate line; action 5 records or spawns a copy | extra action with a delayed effect |
| dc22 | panels with silhouettes and objects to arrange | shape matching across panels |
| tu93 | hazards strike when the avatar is next to them | timing hazards |

Round 4 builds synthetic families for the classes that recur (`synth4.py`): cross-stencil
boards, button actuators, multi-box pushing and a blocked mirror for training; row-and-column
boards, key rotation (ls20 style) and click-to-select pieces (ka59 style) held out. All frames
use the real style: 64x64, shuffled palette, a remaining-actions bar on the bottom row, level dots
on top. Each family records its source games; a mechanism tuned on a family inherits those
games in the design log, so the fold rule still applies.

### Round 4 results on synthetic games (20 games per family, seeds 0-19)

| Family | freeze-3 | round 4 |
|---|---|---|
| cross (train) | 0 / 83 | 65 |
| actuator (train) | 34 / 81 | 76 (69 per 20 after the stricter button probing that protects tn36) |
| lights (train since round 4) | 0 / 90 | 84 |
| multipush (train) | 1 / 84 | 1-2 |
| mirror2 (train) | 0 / 78 | 1-2 |
| rowcol (held out) | 1 / 72 | 8 |
| rotkey (held out) | 56 / 77 | 58 |
| select (held out) | 2 / 78 | 0 |
| switch (round-3 held out) | 78 / 90 | 78 |
| mixed (round-3 held out) | 52 / 90 | 60 |

Value iteration on the fitted effect model, used first (before target picking), lost on the
held-out families (59 vs 66 on rowcol + rotkey + select); used as a fallback when no target is
left it gained (204 vs 196 on all five held-out families), so it ships as a fallback. The
contact-value prior learned from 168 self-play games (5,130 contacts; rarest colour +0.24,
untouched +0.25, avatar colour -0.22) changed nothing on held-out families (205 vs 204), so it
is off by default.

## Round 5 (not frozen): evidence carried across levels, selection, marked tiles

| Version | Dev levels | Unseen-game levels |
|---|---|---|
| freeze-4 | 69 | 29 |
| round-5 candidate a | 64 | 28 |
| round-5 candidate b (carry only from earlier levels, selection widening gated) | 69 | 29 |

Candidate a lost lf52 seed 1 (unseen) because the appearance memory was also applied within
the level, and sc25 dev levels because the wider piece selection fired there. Candidate b fixes
both and matches freeze-4 exactly on development games, so there is no freeze-5.

Synthetic games (20 per family, seeds 0-19):

| Family | freeze-4 | round 5 |
|---|---|---|
| select (held out) | 0 | 17 / 78 |
| rowcol (held out) | 8 | 24 / 72 |
| rotkey (held out) | 58 | 58 / 77 |
| switch (round-3 held out) | 78 | 78 / 90 |
| mixed (round-3 held out) | 60 | 56 / 90 |
| marked (train, ft09 mixed tiles) | - | 49 / 78 |
| pick (train, ka59/cn04 selection) | - | 7 / 82 |

What changed: (1) the volatile mask and a position-free click-appearance memory carry from
earlier levels, and the effect model resets a colour's evidence when a confident prediction
fails; (2) the click model learns a separate stencil for tiles drawn with a mark (by
appearance), probes untested kinds and plain tiles, and retries goals when new evidence
arrives; (3) piece selection: pieces may be single-colour regions, any piece with a place of its
shape (or its box's outline) can be chosen, places' colours are learned and never chosen, a
placed piece is left alone and another selected, and the avatar is re-learned after a selection
click. The wider selection only turns on after a piece has been placed in this game.

## Round 6 (not frozen): an EMPA-style theory learner

After Tsividis et al. 2021 (EMPA). `theory.py` holds the world model as a small program: object
classes are colours at the avatar's lattice positions; each class has interaction rules from a
DSL (pass, block, destroy, push, kill, win, toggle other classes), fitted per (class, agent
state) from every contact, whoever chose the move. As in EMPA the maximum-a-posteriori rule is
kept, and a contradiction makes the rule conditional instead of discarding it: rare passable or
blocking classes are retested when the agent state (pick-ups) changes; a class that won a level
before but not now needs the classes present now (and never at a win) cleared first (EMPA's
count(class) == 0 termination rules); a failed win is retried only after the world changes.
Exploration contacts each class the theory cannot predict; a cross-game prior over first-contact
outcomes (colour-free features, counted in self-play on training families) orders those
contacts. Planning is breadth-first search with novelty pruning over predicted states (avatar
position, removed and moved objects, pick-ups, toggled classes) towards a predicted win, else an
exploratory contact, else a pick-up; every step replans from the refitted theory.

Results on synthetic families (10 games each, seeds 0-9):

| | no theory (round 5) | theory, full | theory + rule prior | theory, exploit only |
|---|---|---|---|---|
| keydoor (train) | 27 | 39 | 39 | 30 |
| coins (train) | 27 | 38 | 33 | 23 |
| push (train) | 19 | 6 | 13 | 20 |
| energy (train) | 33 | 32 | 27 | 33 |
| hazard (train) | 47 | 43 | 41 | 47 |
| switch (held out) | 42 | 42 | 42 | 42 |
| mixed (held out) | 34 | 32 | 32 | 34 |
| rotkey (held out) | 30 | 23 | 20 | 25 |
| select (held out) | 8 | 4 | 7 | 8 |
| held-out total | 114 | 101 | 101 | 109 |

The theory learner wins where it was traced (keydoor, coins) and loses on the held-out families,
mostly rotkey, where the thing that matters (the key's orientation) is not in its agent state.
On the real development games (seeds 0-1, everything else as in round 5) the full theory
learner clears 24 levels against 27 without it (cn04 -2, sc25 -1, the rest equal), so no
cross-validation was spent on it and there is no freeze-5. It is off by default
(`theory=False`). Why it falls short, as far as the traces show: the agent state is only a
pick-up count, so rules that depend on other state (a key's orientation, a selected piece) look
contradictory; classes are single colours at lattice cells, which splits multi-colour objects;
and exploring every unknown class costs more actions than the 5x budget leaves on easy levels.

## Round 6b: the theory learner given a fair test

Changes on top of round 6 (`agent.obj_map`, `class_at`, `t_state`, `theory_step`, `click_rule`):

1. Object classes by appearance: 8-connected regions of uncommon colours (multi-colour shapes
   included), matched by colour set and shape. A colour is common (floor, wall, background) when
   it has at least six avatar-sized cells' worth of pixels. (The first cut used "15% of the
   frame", which made a whole small maze one object.)
2. Richer agent state: pick-ups, the avatar's appearance (orientation, colour), and the pictures
   in indicator boxes, learned as places that change away from the avatar when it touches
   something (a key display, a counter).
3. Exploration under budget ("voi" mode): a predicted win is always taken; an exploratory contact
   or pick-up only if its path is at most half the actions left in the level and the cross-game
   prior does not expect a loss; otherwise the target-based navigator acts and the theory keeps
   learning from its moves. "Exploit" mode plans with the theory only for a predicted win.
4. Click rules in the same theory: each click records a rule for the clicked class (none,
   stencil, select, change). Execution still goes through the click model's linear solver and
   the selection code; this part is a shared record, not yet a single planner.

Synthetic families, 10 games each (seeds 0-9):

| | round 5 (no theory) | voi mode | exploit mode |
|---|---|---|---|
| keydoor / coins (train) | 27 / 27 | 41 / 37 | 30 / 23 |
| push / energy / hazard (train) | 19 / 33 / 47 | 9 / 34 / 47 | 20 / 33 / 47 |
| switch (held out) | 42 | 19 | 42 |
| mixed (held out) | 34 | 34 | 34 |
| rotkey (held out) | 30 | 20 | 30 |
| select (held out) | 8 | 9 | 10 |
| **held-out total** | **114** | **82** | **116** |

On the real development games (seeds 0-1) exploit mode clears exactly what round 5 clears: 27
levels, with no game different. Voi mode was not run on the real games because it lost badly on
the held-out families. Neither mode gains on both measures, so no cross-validation was spent and
there is no freeze-5. The theory stays off by default (`theory=False`; `theory_mode="voi"` when
switched on).

### Why the theory learner does not beat round 5

- It wins where the rules it can express are the whole game: keys and doors, coins, hazards.
  There it is better than target picking (keydoor 27 -> 41, coins 27 -> 37).
- It loses where the level depends on something its theory cannot say. In switch a contact
  changes other cells and the theory's agent state starts to include those cells, so every
  rule has to be relearned in each new state, and the budget runs out. In rotkey the lock
  depends on the key's orientation: with the indicator in the state this is learnable in
  principle, but each orientation is a new state that needs its own test contact.
- Exploring every class it cannot predict costs more actions than the 5x budget leaves. When
  the exploration is left to the old navigator (exploit mode), the theory only adds planning
  to known wins, and the result equals round 5.
- On real games the real obstacles are different again: the failing development levels need
  multi-step programs of clicks (tn36), editing towards a reference (sk48, tr87, sb26 later
  levels), or actions with delayed effects (g50t). A contact-rule DSL does not express those.

### Status: ARC-3 on hold

Six rounds moved unseen-game levels from 27 to 29 (round 4) and no further; the held-out real
games scored 3-4 of 82 on every freeze. The synthetic families showed large gains on the
mechanics each round targeted and small ones on families held out from the design. The honest
summary is that each added mechanism covers the games it was built for; neither the contact-rule
theory learner nor the earlier heuristics found the structure of unseen real games within the
5x action budget.

## Parts and how they connect

```
frame ──► PERCEPTION ──────────────► state key ──► EXPERIENCE GRAPH ──► EXPLORER
            │  regions, volatile mask      (hash)        edges, deaths         untried actions,
            │  animation-frame changes                                         walk to frontier
            ▼                                                                      ▲
        ACTION-EFFECT MODEL ──► avatar template, key offsets, turn keys,           │
            │                    passable / blocking / deadly colours,             │ fallback
            │                    click-kind response rates                         │
            ▼                                                                      │
        GOAL PROPOSER ──► docking spots, exact-fit slots, salient objects ──► PLANNER (A*)
            │                                                                      │
            │   REFERENCE PATTERNS (click games, patterns.py)                      │
            │     scaled-picture constraints (MiniMap) ─► tile clicks              │
            │     slot filling from a palette (SlotFill) ─► pick/put clicks, submit│
            ▼                                                                      ▼
        ARBITER: probe ► reference patterns ► turn/navigate ► select another object ► explore
                                                                   │
        CREDIT + MEMORY ◄── level cleared / budget spent ◄─────────┘
          TD(lambda) trace over option features; sparse updates; persists across levels/games
```

| Part | Code | What it does now | Known gaps |
|---|---|---|---|
| Perception | `components`, `update_volatile`, `key` | Single-colour regions; edge-band and 1-px line changes become a volatile mask (step bars), whole rows or columns at a time. Round 3: a thin line masks its whole row only if the row is within 12 px of the top or bottom (columns: left or right); before, a change near the left edge could mask a play-area row | Lives/HUD panels inside the play area are not separated from the world |
| Action-effect model | `find_motion`, `learn_motion`, `retemplate`, `Stats`, `memo` | Shape-based motion per key; avatar template kept across moves when the shifted template still matches (motion masks only see changed edges); keys that reshape the avatar in place are turn keys; colours entered vs blocked; colours of things that killed the avatar | No model of *what else* changed (doors, toggles, HUD) |
| Experience graph | `edges`, `adj`, `path_to_frontier`, `td` (horizon.Planner) | Hashed states, death edges, RESET edge; TD backups give deaths -1 and unusual world changes +0.3 | Graph resets each level |
| Goal proposer | `targets`, `dock_positions` | Docking spots (every pixel of an avatar marker colour lands on the same colour elsewhere: pins on pins); exact-fit slots; rare colours; lock targets filtered by indicator matching | Refills and other resources are not planned for |
| Turning | `turn_for_dock`, `turned` | If no docking spot exists now but one exists after a quarter turn of the template, press a known turn key | Flips are not tried |
| Planner | `plan_to`, `cell_cost` | A* over avatar positions with learned walls, unknown-colour cost, dead cells, deadly colours (blocked) and cells next to them (+12) | No planning over world state |
| Reference patterns | `patterns.MiniMap` | Lattice of single-colour tiles where some tiles hold a 3x3 picture: the picture describes the 3x3 neighbourhood (one picture colour = "same colour as my centre", the other = "a different colour"). Which colour means "same" comes from worked examples, is remembered across levels, and otherwise both are tried. Tiles are clicked until they agree; tiles that do not respond are skipped | Actuator tiles that flip several tiles (ft09 level 5) |
| Reference patterns | `patterns.SlotFill` | A row of identical empty slots, a reference row of hollow objects with distinct colours (same count) and a palette row of solid objects: pick the matching palette colour, put it in the slot, check, then press each other key once (submit). Slots inside nested frames are read depth first (a frame that reaches into another frame is read at that point) | Other slot layouts (sb26 level 3 onwards) |
| Indicator matching | `patterns.indicator_pairs`, `targets` | Two small pictures in the same ink colour drawn at different scales (a key shown in a corner and a lock on the map) form a pair. While they differ, the lock is not a target (change the key first); once they match, the lock gets a bonus | ls20 level 2 also needs energy refills on the way; not solved |
| Control selection | `select_other` | When the controlled object has nothing left to reach, click the nearest other object that shares its colours; the avatar is then re-learned by moving | Does not yet plan which object should go where |
| Explorer | `explore`, `candidates`, `recent_penalty` | Untried actions by learned response rate; fresh regions get a bonus; recently clicked objects a penalty; in avatar games the explorer walks to unseen positions | — |
| Arbiter | `act` | Probe each key, then reference patterns (click games), then turn/navigate, then select another object, then explore; stall detector and cooldown | — |
| Safety | `safe` | Each newer mechanism runs inside a guard: if it raises on an unexpected layout it is switched off for that game and play continues | — |
| Credit + memory | `credit`, `mem["w"]` | Eligibility trace over option features within a game | Cross-game training hurt (see log), so none is shipped |
| Solution replay (round 3) | `record_solution`, `sig_maker`, `sig_match` | Goal inference from the level-clearing transition: the shortest known route from the level start to the clearing action is read off the experience graph; every click on it, and everything the avatar touched with the last move, is remembered by appearance (whole object, or colour + shape, positions left out). In the next level, same-looking click targets get +0.5 and same-looking walk targets +1.0 | Only a bias; does not replay order or counts |
| Region matching (round 3) | `priors.RegionMatch` | "Make region A look like region B": A is a region where a click changed only that region (evidence from play); B is any other object of the same shape at 1-4x scale, under the 8 turns and flips. Cells are read at the size a click changes. Hypotheses in prior order: plain copy before turned copies; same colours, then fitted colour map, then the swapped map. Wrong cells of A are clicked; then each key is pressed once (submit) | Built on synthetic frames only; fires in one development game (cn04) and solves nothing there |
| Shape coincidence (round 3) | `learn_companion`, `comp_ratio`, `coincide_targets` | A moving object should come to rest on a still object of exactly its shape (any colour). Works for the avatar and for a companion that moves with it (a mirror image): the companion's step is learned as +-1 times the avatar's step per axis, and the target is the avatar position that puts the companion on the outline | Shapes must match exactly; rotations not tried |
| Timer deaths (round 3) | `observe` (death branch) | Two deaths after the same number of actions since the reset mean a timer, not a place: the dead cells, dead moves, death edges and deadly colours learned from those deaths are taken back, and walk targets farther than the actions left are skipped | Refills are not read from the status bar |
| Standing on targets (round 3) | `plan_to`, `reached` (`enter_goal`) | A walk target counts as reached only when the avatar stands on it; before, any touch counted, diagonals included, so keys and coins were "reached" and never picked up. Walls are still found by bumping: the planner may step into a goal, and a refused step drops it | Costs ar25 its quick level 1 in some seeds (it now walks onto a long border line first) |
| Pushing (round 3) | `learn_push`, `push_step` | A colour that appears one step further on after the avatar walks into it is pushed. Breadth-first search over (avatar, object) positions puts the object on a still object of the same size and area; pushing has priority over other walk targets; if the object is stuck, the level is reset | One object at a time; no dead-square analysis |
| Revisit and forget (round 3) | `navigate`, `forget_blocks` (`revisit`) | When every reachable target has been touched, touched targets are forgotten (up to 3 times a level): an exit may work only after the coins. After any target is reached, refused steps into rare colours are forgotten: a key may have opened the door | — |
| Floor from the ring (round 3) | `find_motion` (`ring_floor`) | The floor colour of a move is the changed colour that also surrounds the change. Before, stepping onto a goal tile made the avatar's own colour the "floor", the move was missed and the goal learned as a wall | — |
| Learned walk targets (round 3) | `lt_weights`, `targets` (`learned_targets`) | Adds w . features to each walk target's score; w learned by batched self-play (`gpu_learn.py`) | Off by default; see results |
| Online effect model (round 3) | `priors.EffectModel`, `contact_colour`, `targets` (`effect_model`) | Learning inside the game, the way in-context learning fits a model during inference: every keyboard step adds a data point (colour stepped into, outcome: pass, blocked, vanish, stay, push, die, clear) to a count model that is refit at once and kept across levels. Walk targets are scored by the model's expected value plus a bonus that shrinks with evidence, so the agent tests what it cannot yet predict; colours that the model says kill are dropped | Clicks still use the older response-rate statistics |
| Click-effect model (round 4) | `priors.ClickModel`, `solve_mod` | In-context fit for clicks: on a lattice board, each click adds evidence about which offsets change (counted against the offsets that were on the board, so edge clicks do not hide the stencil) and how colours step around a cycle; clickable objects off the board get their own observed effects. An interior tile is probed when nearby offsets are unknown; untested buttons are probed once a button has shown that it drives the board. Goals: a reference picture of the board's shape, else a uniform board; the click counts come from solving a linear system modulo the cycle length. A wrong prediction refits and replans. Gated: only in games without a moving avatar, and only after the stencil has predicted one click correctly | Stencils that depend on the tile (ft09's mixed tiles) and effects outside the lattice |
| Multi-object pushing (round 4) | `push_step`, `push_search` | Every object-target pair is tried, nearest first, with the other pushed objects as obstacles and refused steps respected | Two-box interactions are still rarely solved |
| Mirror planning (round 4) | `comp_step` (`mirror_plan`, off) | Search over (avatar, companion) positions where either can be blocked; capped at 40 calls a level. Off: it cost ar25 all its levels and did not solve the synthetic mirror family | Companion tracking drifts |
| Value iteration (round 4) | `vi_step` | Dynamic programming over avatar positions on the fitted effect model (reward: each colour's expected outcome value plus its uncertainty bonus; walls and deadly colours excluded; integral images make the map fast). Fallback when no target is left | Rewards are not consumed in the model |
| Reset economy (round 3) | `explore`, `path_to_frontier` | A reset costs 6 extra steps in the frontier search, and no reset is made when no frontier exists anywhere (a random action instead) | — |

## What goes wrong, grouped by missing capability

| Group | Missing capability | Development games | Status in freeze-2 |
|---|---|---|---|
| A | Ignore status displays | all | Volatile mask (done) |
| B | Walk the avatar to a salient goal | tu93, ls20, sc25, dc22, g50t | A* to salient targets (done) |
| C | World must be changed before the goal is reachable | dc22, sc25, ls20, g50t, lf52 L2 | Unusual world changes reset targets; no explicit subgoal search yet |
| D | Choose which object is controlled | ar25, cn04, ka59 | `select_other` (first version); cn04 level 1 now solved by docking |
| E | Make one region match a reference | ft09, sb26, tr87, sk48, tn36, ls20 | MiniMap (ft09 levels 1-4), SlotFill (sb26 levels 1-2), indicator matching (ls20 key vs lock; level 2 still unsolved); tr87 open |
| F | Place an object exactly (slot, outline, connector) | ka59, cn04, ar25 | Exact-fit slots and docking with turns (cn04 level 1) |
| G | Effects visible only inside animation frames | tn36, sb26, sc25, g50t | Animation-frame responses detected for clicks |
| H | Small combinatorial search | lf52, sk48 | Graph explorer with response-rate pruning |
| I | Deadly cells and hazards | tu93 | Dead cells by position, deadly colours learned from the death animation |

## Rules for changes

- A change should add or fix a mechanism that serves a whole group above, not one game.
- Every change is checked on all development games with seeds 0-4 and must pass the golden
  gate (`gate.py`): no game may clear fewer levels than in `golden.json` (recorded from
  commit 116d1e8 over the same five seeds).
- Held-out games are never played during development.

## Log of findings

- Some games reuse the observation object, so the previous frame must be copied before
  stepping. Before this fix the agent saw no change at all in those games.
- With 20x the human budget instead of 5x, freeze-1 clears 6 levels instead of 3. Most failures
  are missing capabilities, not efficiency.
- Spreading clicks over distinct objects (group H and toggle puzzles) added cn04 and lf52 level 1.
- Exact-fit slots made every repeated floor tile a target; repeated tiles are now excluded.
- A moving mirror image (ar25) breaks single-object motion detection; motion is now tried per
  cluster of changes, preferring the cluster that contains the avatar.
- A colour-free cross-game feature memory lowered development results (14 -> 10-12 levels over
  three seeds) and failed the gate, so the agent learns within a game only.
- Objects that turn while moving (sc25) defeated colour-exact motion matching. Motion is now
  accepted on shape, and the avatar is re-learned by moving when it changes shape.
- Animation-only responses are not credited: in lf52 refused clicks play a 28-pixel animation.
- Freeze-2, regressions of candidate-2: lf52 dropped to 0 because clicks and keys were credited
  only when they reached a never-seen state (`credit_novel`) and minority-colour cells got a
  click bonus (`odd_bonus`). In lf52 most useful moves revisit states. With both off, lf52 is back
  to 5/5 seeds and sc25 still clears (6 levels over five seeds in that ablation). cn04 dropped
  because shape-based motion made it an avatar game, where the planner had no useful target; the
  new docking target solves cn04 level 1 in every seed (17 actions, human 29).
- The motion mask of a moving object only covers the pixels that changed. Re-deriving the
  avatar template from it after each move shrank cn04's piece to a 3-pixel strip. The template is
  now kept whenever the old template, shifted by the detected offset, still matches the frame.
- ft09: tiles with a 3x3 picture constrain their neighbours. In level 1 three worked examples
  show that white picture cells mean "same colour as the centre"; the agent remembers this and
  solves levels 1-4 with 4, 7, 14 and 16 clicks (human 43, 12, 23, 28). With three tile colours
  (level 4) "different" is a set constraint, so a tile is clicked until its colour is allowed.
  Level 5 adds tiles that flip their four neighbours at once; not handled.
- sb26: the reference row, slots and palette are found from the layout alone; levels 1 and 2 are
  solved in 11 and 18 actions (human 18 and 28). Level 2 nests one frame inside another; the
  depth-first reading order was checked by hand before it was coded.
- tu93 level 3: the hazards are red blocks that strike when the avatar comes next to them. The
  killer is the rarest colour that moves in the death animation (plus colours touching it), and
  the planner keeps a step away from it. The level is still not solved: the only route passes the
  hazards.
- ls20: the lock picture and the key display in the corner differ by a turn in level 2 (and at
  the start of level 1, where the agent happened to cross the rotator on its way). Indicator
  matching now keeps the agent off the lock until they match, but the route to the rotator is
  longer than the energy bar, so the avatar dies before it gets there. Energy refills (yellow
  squares) would have to be planned as subgoals.
- ft09 level 5, tr87 (the query symbols are transformed, not copied from the table) and sb26
  level 3 are the nearest open reference-matching cases.
- Single-game successes at 5x budget are often a coin flip (lf52 and cn04 clear in some seeds
  and not others with the same code). Five seeds are the minimum for a fair gate.
