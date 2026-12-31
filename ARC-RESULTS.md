# Code-only ARC solver: results

The solver in `arcsolve/` is plain Python (standard library only). No neural network runs at any
point. It sees the demonstration pairs and the test inputs, never the test outputs. How the parts fit
together, and the failure taxonomy that guided the work, are in [ARC-MAP.md](ARC-MAP.md).

## Scores at the freeze (tag `arc-freeze-1`)

Pass@2 is the ARC Prize score (two attempts per test input). "First attempt" uses only the first.
Development numbers are what the work was tuned on; the holdout was never used to choose changes.

| Split | Budget per task | ARC-AGI-1 pass@2 | first attempt | ARC-AGI-2-only pass@2 | first attempt |
|---|---|---:|---:|---:|---:|
| Development (309 / 186 tasks) | 6 CPU-s | 214.5 (69.4%) | 201.7 (65.3%) | 13 (7.0%) | 12 (6.5%) |
| Development | 20 CPU-s | DEV20_A1 | DEV20_A1P1 | DEV20_A2 | DEV20_A2P1 |
| Holdout (90 / 47 tasks) | 6 CPU-s | 40 (44.4%) | 39 (43.3%) | 2 (4.3%) | 2 (4.3%) |
| Holdout | 20 CPU-s | 42 (46.7%) | 40 (44.4%) | 3 (6.4%) | 3 (6.4%) |
| Holdout, starting solver (base1) | 6 CPU-s | 29.5 (32.8%) | — | 0 (0%) | — |

The old frozen solver (fd2c5bf) solved 87/400 ARC-AGI-1 training tasks and scored 34/400 (8.5%) and
0/120 on the public evaluation sets.

**What the holdout says.** Development rose from 35% to 69% while the ARC-AGI-1 holdout rose from 33%
to 44–47%. About a third of the development gain transfers; the rest is mechanisms that fit particular
development tasks. The public evaluation sets are harder than the training sets, so expect lower
scores there than on this holdout. A plausible range for ARC-AGI-1 public evaluation is the high teens
to the mid twenties; for ARC-AGI-2 public evaluation, 0–4%. These are guesses, not measurements.


## Scoring rules

- Two attempts per test input, as in ARC Prize. A task with several test inputs scores the fraction
  answered exactly. "First attempt" counts only the first prediction.
- Development data: ARC-AGI-1 training (399 tasks) and ARC-AGI-2 training without the 376 tasks that
  are really ARC-AGI-1 evaluation tasks (624 tasks). 391 of those 624 share IDs with ARC-AGI-1
  training, so ARC-AGI-2 scores below use only the 233 ARC-AGI-2-only tasks unless stated.
- Internal holdout: tasks whose `sha256(id) % 5 == 0` (a fixed 20%), the same rule for both sets.
  The holdout was scored only at milestones and never used to choose changes.
- The search order was learned from solved development tasks only (`learn_order.py`).

## Reproduce

```sh
cd penlogic/public            # branch arc, commit/tag below
python3 -S arc_eval.py run NAME --sets arc1,arc2new --split dev --workers 3 --budget 6
python3 -S arc_eval.py run NAME --sets arc1,arc2new --split holdout --workers 3 --budget 6
```

Blind scoring of a sealed folder writes predictions before reading any answer, refuses to overwrite
an existing prediction file and prints its sha256:

```sh
python3 -S arc_eval.py score FOLDER N_TASKS OUT.jsonl --workers 3 --budget 20
```

## Published results to compare against (checked 31 December 2026)

Non-neural program search:

| System | ARC-AGI-1 | ARC-AGI-2 | Source |
|---|---|---|---|
| icecuber (2020 Kaggle winner, C++ DSL search) | 39.0% public eval pass@2 (secondary source; a 2024 rerun gives 34.4% first attempt + 4.8% second); 20.6% top-3 on the 2020 hidden test; 17.0% semi-private | 1.6% semi-private | arXiv 2611.13831 Fig. 3; ironbar.github.io/arc24 iteration 06; arXiv 2412.04604; arcprize.org/leaderboard; arXiv 2505.11831 Table 1 |
| FairlySymbolic (C++ evolutionary search, 2026) | 27.5% public eval (110/400, pass@2, 3,840 s/task) | 2.5% public eval, 2.5% semi-private | arXiv 2611.13831 |
| AlexNot (symbolic, about 30 CPU-s/task, 2026) | 17.6% public eval | 13.3% public eval (self-reported; authors estimate about 6.9% semi-private and say they had played all public tasks) | ncase.me/alexnot-paper/AlexNot2026.pdf |
| Best single DSL search at ARC Prize 2024 (Agnis Liukis) | 40% on the 2024 private set | — | arXiv 2412.04604 |

Best overall (any method): ARC-AGI-1 semi-private 98.5% (several frontier models, late 2026); ARC-AGI-2
semi-private 95.8% (GPT-6.3 Astra Max), Kaggle 2026 private winner 91.25% (arcprize.org/leaderboard,
arcprize.org/competitions/2026). Those systems use large neural models.
