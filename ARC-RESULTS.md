# Code-only ARC solver: results

The solver in `arcsolve/` is plain Python (standard library only). No neural network runs at any
point. It sees the demonstration pairs and the test inputs, never the test outputs. How the parts fit
together, and the failure taxonomy that guided the work, are in [ARC-MAP.md](ARC-MAP.md).

RESULTS_TABLE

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
