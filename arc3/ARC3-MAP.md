# ARC-AGI-3 agent: design map

This is the working map of the code-only agent in `agent.py`. Update it whenever a part changes.
The agent sees only frames, legal actions, level counts and game state. Nothing here reads game
source, and nothing is tuned on held-out games (`split.json`).

## Versions

- **arc3-freeze-1** (frozen for the held-out run): the agent from commit 116d1e8. It passes the
  golden gate because it defines it: over development seeds 0-4 it clears 21 levels in total
  (ls20 5, tu93 10, lf52 4, cn04 2; no wins).
- **arc3-candidate-2** (not frozen): adds shape-based motion for turning objects, avatar
  re-learning, odd-colour clicks, novelty-based credit, a local-appearance click memory, undo-key
  detection and limited probing. Over the same five seeds it clears 29 levels (adds sc25 9 and
  tn36 4) but loses cn04 (2 -> 1) and lf52 (4 -> 0), so it fails the no-regression gate. With
  `credit_novel=false, odd_bonus=0` lf52 recovers (5/5) but cn04 stays at 0/5.

The table below describes the candidate; rows marked "candidate" are not in freeze-1.

## Parts and how they connect

```
frame ──► PERCEPTION ──────────────► state key ──► EXPERIENCE GRAPH ──► EXPLORER
            │  regions, volatile mask      (hash)        edges, deaths         untried actions,
            │  animation-frame changes                                         walk to frontier
            ▼                                                                      ▲
        ACTION-EFFECT MODEL ──► avatar template, key offsets,                      │
            │                    passable / blocking colours,                      │ fallback
            │                    click-kind response rates                         │
            ▼                                                                      │
        GOAL PROPOSER ──► salient objects, exact-fit slots ──► PLANNER (A* over avatar positions)
                                                                   │
                                                                   ▼
                                                    ARBITER: probe ► navigate ► explore
                                                                   │
        CREDIT + MEMORY ◄── level cleared / budget spent ◄─────────┘
          TD(lambda) trace over option features; sparse updates; persists across levels/games
```

| Part | Code | What it does now | Known gaps |
|---|---|---|---|
| Perception | `components`, `update_volatile`, `key` | Single-colour regions; edge-band and 1-px line changes become a volatile mask (step bars), whole rows or columns at a time | Lives/HUD panels inside the play area are not separated from the world; selection highlights are not recognised |
| Action-effect model | `find_motion`, `learn_motion`, `Stats`, `memo` | (candidate) Shape-based motion per key (handles turning objects, mirror images, step sizes that change), avatar template, colours entered vs blocked, dead cells; click kinds and keys are credited only when they reach a never-seen state; a click on a spot that looks the same as before is predicted to do what it did then; keys that return to the previous state are marked as undo | No model of *what else* changed (doors, toggles, HUD); no selection model |
| Experience graph | `edges`, `adj`, `path_to_frontier`, `td` (horizon.Planner) | Hashed states, death edges, RESET edge to level start; TD backups give deaths -1 and unusual world changes +0.3, and frontier choice adds 0.3 x state value | Graph resets each level |
| Goal proposer | `targets` | Rare colours, avatar colours, exact-fit slots; visited set reset when the world reacts | No notion of reference/target pairs (match-the-example goals) |
| Planner | `plan_to` | A* over avatar positions with learned walls, unknown-colour cost, dead and blocked moves | No planning over world state (toggles, ghosts, selections) |
| Explorer | `explore`, `candidates`, `recent_penalty` | Untried actions by learned response rate; regions that just appeared get a bonus; recently clicked objects get a penalty (re-clicking usually undoes); in avatar games movement keys are left to the planner and the explorer walks to unseen positions | Still blind to what the clicks should achieve (group E) |
| Arbiter | `act` | (candidate) Probe each key once per level (movement keys twice if something already moved), then navigate, then explore; after reaching a target try untried non-movement keys there; re-learn the avatar by moving when it changes shape; stall detector and cooldown | — |
| Credit + memory | `credit`, `mem["w"]` | Eligibility trace over option features, pushed towards 1 on a level clear, slight decay on failure; within a game only | Cross-game training hurt (see log), so none is shipped |

## What goes wrong, grouped by missing capability

Taken from hand play of all 14 development games (subagent reports) and agent traces.

| Group | Missing capability | Development games | Mechanism that would cover the group |
|---|---|---|---|
| A | Ignore status displays (step bars, lives) | all | Volatile mask (done; check row-53 style bars and lives) |
| B | Walk the avatar to a salient goal | tu93, ls20, sc25, dc22, g50t | Avatar model + A* to salient targets (done) |
| C | World must be changed before the goal is reachable (buttons, plates, spells, rotators, ghost takes) | dc22, sc25, ls20, g50t, lf52 L2 | Interaction loop: alternate "try world-changing actions" with navigation; remember which actions changed the world and re-plan after each change |
| D | Choose which object is controlled (click to select, key 5 cycles) | ar25, cn04, ka59 | Selection model: clicks/keys that change which object moves; plan per selectable object |
| E | Goal is to make one region match a reference region (examples, dictionary, target row or strip, key vs door) | ft09, sb26, tr87, sk48, tn36, ls20 | Reference matching: find repeated layouts, score editable region against the reference, prefer edits that increase the match |
| F | Place an object exactly (slot, outline, connector) | ka59, cn04, ar25 | Exact-fit targets (first version done); needs selection (D) |
| G | Effects visible only inside animation frames | tn36, sb26, sc25, g50t | Use any changed animation frame as a response signal (done for clicks); track motion across animation frames |
| H | Small combinatorial search (peg jumps, pushes) | lf52, sk48 | Graph explorer with response-rate pruning (exists); needs budget-aware ordering |
| I | Deadly cells | tu93 | Death edges and dead moves (done) |

Most budget is lost to C and E. B already clears levels in tu93 and ls20.

## Rules for changes

- A change should add or fix a mechanism that serves a whole group above, not one game.
- Every change is checked on all development games with seeds 0-4 and must pass the golden
  gate (`gate.py`): no game may clear fewer levels than in `golden.json` (recorded from
  commit 116d1e8 over the same five seeds).
- Held-out games are never played during development.

## Log of findings

- Some games reuse the observation object, so the previous frame must be copied before
  stepping. Before this fix the agent saw no change at all in those games.
- With 20x the human budget instead of 5x, the same agent clears 6 levels instead of 3
  (ft09, lf52, ls20, tu93 x3). Efficiency matters, but most failures are missing capabilities.
- Spreading clicks over distinct objects (group H and toggle puzzles) added cn04 and lf52 level 1.
- Exact-fit slots made every repeated floor tile a target; repeated tiles are now excluded.
- A moving mirror image (ar25) breaks single-object motion detection; motion is now tried per
  cluster of changes, preferring the cluster that contains the avatar.
- A colour-free cross-game feature memory (TD-trained over two passes of the development
  games) lowered development results (14 -> 10-12 levels over three seeds) and failed the gate.
  With only a handful of cleared levels, the cross-game signal is mostly "features used in
  failing games", so the shipped agent learns within a game only (across its levels).
- Objects that turn while moving (sc25 after its shrink spell) defeated colour-exact motion
  matching. Motion is now accepted on shape, with colour agreement as a tie-breaker, and the
  avatar is re-learned by moving when it changes shape.
- Among many same-shaped cells, cells of a minority colour get a click bonus (the active keypad
  cells in sc25). This is a weak form of group E: it finds what is editable, not what to make.
- A turn in place still sometimes registers as a one-pixel diagonal move; the next real move of
  that key overrides it.
- Animation-only responses are not credited by default: in lf52 refused clicks play a 28-pixel,
  16-frame animation, the same size as tn36's Run button. Crediting them made the agent click
  empty cells for most of its budget.
- lf52 (peg jumps) remains a deep search with dead ends. The explorer finds the first jumps but
  wanders among known states afterwards; group H needs dead-end detection that does not also
  cost the games where restarting is wasteful.
- Single-game successes at 5x budget are often a coin flip (lf52 and cn04 clear in some seeds
  and not others with the same code). Five seeds are the minimum for a fair gate, and even then
  a per-game no-regression rule blocks changes that trade one lucky game for two reliable ones.
