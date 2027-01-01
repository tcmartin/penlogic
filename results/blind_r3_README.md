# Blind test set, round 3

Read this only after the scoring run. The library's author should not open
`tasks.jsonl`, `gen.py` or this file before scoring.

Every family here is new: none repeats a round-2 rule.

## Run it (once)

```
/home/trevor/anaconda3/envs/cool/bin/python3 score.py /path/to/library results.jsonl
```

`/path/to/library` is the folder that contains the `icl` package. `score.py` is
round 2's scorer, unchanged. It calls `api.solve(examples, query)` for every
task, with examples as a list of `(input, output)` tuples and values as plain
Python ints, strings, lists and lists of lists. Each call has a 60-second limit
(signal.alarm). Before scoring it makes one untimed warm-up word call
(`[("red","RED"),("blue","BLUE")]`, query `"green"`), which is not scored.

Outcomes: **correct** (not refused, answer equals the expected value exactly),
**wrong** (not refused, an answer given, not equal) and **refused**
(`Answer.refused` is True, the answer is None, or the call timed out or raised;
timeouts and exceptions are noted in the results file). Tuples and numpy values
become lists and plain numbers before comparing, and a float with an integer
value counts as that integer. A refused answer that happened to be right stays
refused and gets the note `refused_but_answer_correct`.

The results file has one JSON line per task. The summary per skill and per
family prints to stdout. Options: `--tasks FILE`, `--limit N`.

Rebuild the tasks with `python3 gen.py`; the seed is fixed (20270303), so the
file is the same each time (sha256 `a8afb589...a459ecb6c1`). The scorer was
checked on 3 tasks (and on a grid/word/sequence mix, which runs the warm-up)
with a dummy `icl` package that always refuses; the dummy was then deleted.

## Counts

690 tasks: 15 per family.

| skill | families | tasks | demonstrations |
|---|---|---|---|
| grids | 12 | 180 | 3 |
| lists | 10 | 150 | 3 or 5 |
| words | 8 | 120 | 3 or 5 |
| numbers | 8 | 120 | 3 or 5 |
| sequences | 8 | 120 | none (continue the sequence, 5-9 terms shown) |

## Families

Grids (values 0-9, every side 3-12):
- `add_frame`: a one-cell border of a fixed color is added around the grid (easy).
- `shift_content`: everything moves by a fixed offset of up to 2 rows/columns; cells pushed off the edge disappear, no wrap-around (easy).
- `hollow_rectangles`: solid rectangles keep only their outline; thin bars (1-2 wide) have no inside and stay (easy-medium).
- `diagonal_rays`: each single dot shoots lines of its color along all four diagonals to the edges (medium).
- `connect_pairs`: two dots of the same color in one row or column are joined by a line of that color; lone dots of other colors stay (medium-hard).
- `remove_isolated`: single pixels with no neighbour (8 directions) are deleted; bigger objects stay (medium-hard).
- `halves_logic`: two halves split by a divider line are combined cell by cell with a fixed logic rule (and / or / xor / neither / left-only / right-only) and drawn in a fixed color (hard).
- `holed_objects_recolor`: all objects share one color; those enclosing a hole get a new color, C-shapes with a gap and solid shapes keep theirs (hard).
- `sort_bars`: vertical bars standing on the bottom are reordered by height (ascending or descending, fixed per task), each keeping its color (hard).
- `size_to_color`: objects of one color are recolored by their cell count (1, 2, 3, 4 each get a fixed color) (hard).
- `denoise_then_crop`: delete isolated single pixels, then crop to the bounding box of the remaining two objects; noise inside that box is blanked (2-step, hard).
- `flip_then_frame`: a fixed rotation/flip, then a one-cell border in a fixed color (2-step, medium).

Lists (small non-negative ints):
- `swap_adjacent_pairs`: swap elements 0-1, 2-3, ...; an odd last element stays.
- `running_max`: prefix maximum.
- `drop_every_kth`: remove every k-th element (k = 2 or 3).
- `clip_to_range`: clamp each value into [lo, hi], fixed per task.
- `interleave_halves`: first half and second half interleaved (a0, b0, a1, b1, ...) (hard).
- `second_largest_distinct`: the second-largest distinct value, a single int; the demos show a repeated maximum (hard).
- `pair_block_sums`: sums of non-overlapping pairs (x0+x1, x2+x3, ...).
- `dense_rank`: each value replaced by its rank among the distinct values, starting at 0 (hard).
- `sort_then_differences`: sort ascending, then adjacent differences (2-step, hard).
- `trim_then_reverse`: drop the first and last elements, then reverse (2-step).

Words (single words, inputs lowercase; all pairs written by hand):
- `past_tense`: past tense, at least two irregular verbs in each set of demos.
- `comparative`: comparative adjectives (bigger, happier, better, worse).
- `cardinal_to_ordinal`: one -> first, twelve -> twelfth, forty -> fortieth.
- `country_to_nationality_capitalized`: france -> French (relation plus capitalization, 2-step).
- `remove_vowels`: drop a, e, i, o, u; a demo contains y whenever the query does.
- `caesar_shift`: every letter shifted by a fixed k in {-2, -1, 1, 2, 3}, wrapping z -> a (hard).
- `letter_cipher`: a made-up letter substitution; the query only uses letters seen in the demos (hard).
- `nonce_suffix_by_last_letter`: made-up suffix A after a final vowel, suffix B otherwise; both cases shown (hard).

Numbers (int -> int):
- `power_of_two`: 2^x.
- `digit_product`: product of the digits; a demo shows a zero digit whenever the query has one.
- `floor_div_k`: x // k, k from 3 to 9.
- `popcount`: number of 1 bits (hard).
- `num_divisors`: number of divisors (hard).
- `rotate_digits_left`: first digit moved to the end (12345 -> 23451).
- `square_then_last_digit`: last digit of x squared (2-step, hard).
- `write_in_binary`: the binary digits read as a decimal number (5 -> 101) (hard).

Sequences (predict the next term):
- `geometric`: constant ratio (2, 3, 4, -2 or -3).
- `affine_recurrence`: each term is k * previous + c (k = 2 or 3) (hard).
- `cubic`: a * n^3 + c over consecutive n (hard).
- `factorial_ratio`: the ratio between terms grows by one each step (hard).
- `repeating_block`: a block of 2-4 digits repeats; at least two full blocks shown.
- `each_term_twice`: an arithmetic sequence with every term written twice.
- `alternating_sign_arithmetic`: growing magnitudes with alternating signs.
- `count_up_blocks`: b; b, b+d; b, b+d, b+2d; ... (hard).

## How well-determined the tasks are

Generators reject a task when inputs repeat, when a variation the query needs is
not shown in the demos (the examples above: thin bars, lone dots, both line
orientations, C-shapes, object sizes, noise inside the crop box, zero digits,
repeated maxima, y in remove_vowels, both suffix cases), or, for lists, numbers,
shifts, flips and halves_logic, when another rule from a confuser set fits every
demo but answers the query differently. Word lists avoid words with two common
answers (for example far, dream, learn).
