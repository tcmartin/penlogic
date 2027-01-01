# Blind test set, round 2

Read this only after the scoring run. The library's author should not open
`tasks.jsonl`, `gen.py` or this file before scoring.

## Run it (once)

```
/home/trevor/anaconda3/envs/cool/bin/python3 score.py /path/to/library results.jsonl
```

`/path/to/library` is the folder that contains the `icl` package. The scorer
calls `api.solve(examples, query)` for every task, with examples as a list of
`(input, output)` tuples and values as plain Python ints, strings, lists and
lists of lists. Each call has a 60-second limit (signal.alarm). Before scoring
it makes one untimed warm-up word call (`[("red","RED"),("blue","BLUE")]`,
query `"green"`) so the first word task doesn't pay for building the word
tables. The warm-up is not scored.

Outcomes: **correct** (not refused, answer equals the expected value exactly),
**wrong** (not refused, some answer given, not equal) and **refused**
(`Answer.refused` is True, the answer is None, or the call timed out or raised;
timeouts and exceptions are noted in the results file). Tuples and numpy values
are turned into lists and plain numbers before comparing, and a float with an
integer value counts as that integer. A refused answer that happened to be
right stays refused and gets the note `refused_but_answer_correct`.

The results file has one JSON line per task (id, skill, family, expected,
answer, refused, confidence, program, kind, outcome, note, seconds). The
summary table per skill and per family prints to stdout.

Options: `--tasks FILE` (another task file), `--limit N` (first N tasks).
Rebuild the tasks with `python3 gen.py`; the seed is fixed (20270101), so the
file is the same each time (sha256 `a1ff0462...8dd1fb`).

## Counts

690 tasks: 15 per family.

| skill | families | tasks | demonstrations |
|---|---|---|---|
| grids | 12 | 180 | 3 |
| lists | 10 | 150 | 3 or 5 |
| words | 8 | 120 | 3 or 5 |
| numbers | 8 | 120 | 3 or 5 |
| sequences | 8 | 120 | none (continue the sequence) |

## Families

Grids (values 0-9, every side 3-12):
- `geom_transform`: one of the 7 rotations/flips/transposes, fixed per task (easy).
- `scale_up`: every cell becomes a k x k block, k = 2 or 3 (easy).
- `tile_pattern`: the input is tiled into a larger grid with some copies flipped or rotated; the layout is fixed per task (easy-medium).
- `gravity`: all colored cells slide to one side (down/up/left/right, fixed per task), keeping their order (medium).
- `fill_enclosed`: the inside of every closed outline box is filled with a fixed color; boxes with a gap in the wall stay empty (medium-hard).
- `crop_unique_color`: several objects share one color and one object has a different color; output is that object's bounding box. Colors change between pairs (medium-hard).
- `recolor_largest_smallest`: all objects have one color; the largest becomes color X and the smallest color Y, the rest stay (hard).
- `count_objects_to_grid`: count the objects (not cells) of one color; output is a 3x3 grid with that many cells filled in reading order in that color (hard).
- `rays_by_color`: single dots of color A shoot a line to the right edge, dots of color B shoot a line down to the bottom edge (hard).
- `geom_then_swap`: a fixed rotation/flip, then two colors swap (2-step, hard).
- `crop_largest_then_scale`: crop the largest object's bounding box, then scale it by 2 (2-step, hard).
- `symmetry_completion`: a left-right mirror-symmetric picture with a rectangle painted over in a mask color; output is the repaired picture (hard).

Lists (small non-negative ints):
- `top_k_desc`: the k largest values in descending order (k = 2, 3 or 4).
- `dedupe_keep_first`: drop repeats, keep the first occurrence.
- `running_sum`: prefix sums.
- `reverse_plus_index`: reverse the list, then add each position's index (2-step).
- `keep_greater_than_first`: keep the elements strictly greater than the first element.
- `rotate_left_k`: rotate left by k (k = 1, 2 or 3; list lengths vary).
- `count_occurrences`: replace each element by how many times it occurs in the list.
- `adjacent_differences`: `[b - a for a, b in zip(xs, xs[1:])]`.
- `filter_parity_then_map`: keep the even (or odd) values, then multiply by k or add k (2-step).
- `run_length_encode`: `[value, count, value, count, ...]`.

Words (single lowercase words; all pairs written by hand):
- `antonym`: opposites, only pairs with one clear opposite in that direction.
- `plural`: English plurals, many irregular (children, mice, leaves, sheep).
- `country_capital`: country to capital (one-word capitals only).
- `male_to_female`: king -> queen, actor -> actress, bull -> cow, etc.
- `animal_young`: dog -> puppy, goose -> gosling, etc.
- `category_nonce_label`: two categories (animals, fruits, colors, body parts, vehicles, clothing, furniture) get made-up labels; label a new word.
- `pig_latin_simple`: move the first letter to the end and add "ay" (only words that start consonant-vowel).
- `antonym_then_reverse`: the opposite word spelled backwards (2-step).

Numbers (int -> int):
- `affine`: a*x + b.
- `digit_sum`: sum of the digits.
- `reverse_digits`: digits in reverse order.
- `x_times_x_plus_k`: x * (x + k).
- `sort_digits_desc`: digits sorted from largest to smallest.
- `plus_own_reverse`: x + reverse(x) (2-step).
- `mod_k`: x mod k, k from 3 to 9.
- `collatz_step`: x / 2 if even, else 3x + 1.

Sequences (5-9 terms, predict the next):
- `arithmetic`: constant difference.
- `quadratic`: constant second difference.
- `tribonacci_like`: each term is the sum of the previous three.
- `two_interleaved_arithmetic`: odd and even positions are two arithmetic sequences with different steps.
- `alternating_multiply_add`: alternately multiply by k and add c.
- `cyclic_differences`: the differences repeat with period 2 or 3.
- `primes_affine`: k * p + c over consecutive primes.
- `add_own_digit_sum`: each term is the previous term plus its digit sum.

## How well-determined the tasks are

Generators reject a task when inputs repeat, when a rule's variation isn't shown
in the demonstrations (for example a gap-walled box in `fill_enclosed`, a value
equal to the first element in `keep_greater_than_first`, non-trivial plurals),
or, for numbers, lists, geometric transforms, tilings, gravity and
`geom_then_swap`, when another rule from a confuser set fits every
demonstration but answers the query differently. Word lists avoid words with
two common answers (for example `small`, `light` as an input, `orange` as a
fruit). Sequences have enough terms to show at least two full periods or
checks of their rule.
