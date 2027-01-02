# Blind test set, round 6

Read this only after the scoring run. The library's author should not open
`tasks.jsonl`, `gen.py` or this file before scoring.

Every family here is new: none repeats a rule from rounds 2, 3, 4 or 5, and none
is a re-parameterisation of one.

## Run it (once)

```
/home/trevor/anaconda3/envs/cool/bin/python3 score.py /path/to/library results.jsonl
```

`/path/to/library` is the folder that contains the `icl` package. `score.py` is
round 5's scorer, unchanged (byte-identical). It calls `api.solve(examples, query)`
for every task, with examples as a list of `(input, output)` tuples and values as
plain Python ints, strings, lists and lists of lists. Each call has a 60-second
limit (signal.alarm). Before scoring it makes one untimed warm-up word call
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

Rebuild the tasks with `python3 gen.py`; the seed is fixed (20270611), so the
file is the same each time (sha256 `0a432754...2b5a876b`). The scorer was
checked on the first 3 tasks, and on a mix of one or two tasks per skill, with a
dummy `icl` package that always refuses; the dummy was then deleted. It has not
been run against the real library.

## Counts

690 tasks: 15 per family.

| skill | families | tasks | demonstrations |
|---|---|---|---|
| grids | 12 | 180 | 3 |
| lists | 10 | 150 | 3 or 5 |
| words | 8 | 120 | 3 or 5 |
| numbers | 8 | 120 | 3 or 5 (5 for the two divisor families) |
| sequences | 8 | 120 | none (continue the sequence, 5-9 terms shown) |

All integers in sequences stay below 10^18.

## Families

Grids (values 0-9, every side 3-12):
- `recolor_by_half`: gray (5) cells in the left half become color A, those in the right half color B; widths are even; a top/bottom split is ruled out (easy).
- `mark_rectangle_corners`: the four corner cells of every solid rectangle are painted a fixed color (easy).
- `extend_segments`: short horizontal or vertical segments that touch no edge grow along their own direction to both edges; both orientations appear in the demos (easy-medium).
- `room_fill_from_seed`: full gray lines split the grid into rooms; a room holding one colored dot is filled with that color, empty rooms stay empty (medium).
- `swap_colors_within_object`: each two-colored rectangle swaps its two colors; the color pair differs between objects, and a single fixed color mapping is ruled out (medium).
- `rectangle_from_corner_dots`: two dots of one color mark opposite corners; the output draws the rectangle's outline in that color; both diagonals are shown (medium).
- `shear_rows`: row i slides right by i (or, per task, by h-1-i), so the grid widens by h-1 (medium-hard).
- `recolor_template_copies`: one colored template object; gray exact copies of it take its color; a gray object with the same cell count but a different shape stays gray (hard).
- `reverse_ring_colors`: nested rectangular rings have their color order reversed; demos include 4+ rings, so "swap outermost and innermost" and ring rotations are ruled out (hard).
- `all_take_largest_color`: every object takes the color of the largest object (by cells); picking by position, bounding box or color number is ruled out (medium-hard).
- `template_copies_then_erase_rest`: copies take the template's color, then every other gray object is deleted (2-step, hard).
- `largest_color_then_flip`: every object takes the largest object's color, then the grid is flipped left-right or up-down (fixed per task) (2-step, hard).

Lists (small non-negative ints):
- `swap_first_and_last`: the first and last elements trade places (easy).
- `subtract_minimum`: every element minus the list's minimum; the minimum is never 0 and varies across demos (easy).
- `product_of_elements`: the product of all elements; a single int (easy).
- `positions_of_value_k`: the 0-based positions where a fixed value k occurs; a demo has k twice or more (medium).
- `count_rises`: how many elements are larger than the one before; a demo has equal neighbours (medium).
- `value_histogram`: the counts of 0, 1, ..., max (so missing values give 0); a demo has a missing value (medium-hard).
- `max_with_mirror`: element i becomes max(x[i], x[-1-i]); odd and even lengths both shown (2-step, medium-hard).
- `zigzag_min_max`: smallest, largest, second smallest, second largest, ... (distinct values) (hard).
- `argsort_indices`: the positions of the elements in ascending order of value (distinct values); ranks are ruled out (hard).
- `sum_of_odd_values`: keep the odd values, then add them up (2-step, medium).

Words (single words, lowercase inputs; all pairs written by hand):
- `animal_home`: bee -> hive, horse -> stable, spider -> web (word knowledge, easy-medium).
- `tool_to_use`: broom -> sweep, needle -> sew, oar -> row (word knowledge, medium).
- `next_day_or_month_capitalized`: monday -> Tuesday, december -> January; a demo of the same kind (day or month) is shown (knowledge plus capitalisation, 2-step, medium).
- `verb_to_ing_form`: make -> making, run -> running, lie -> lying, see -> seeing; the query's spelling type appears in a demo (related forms, medium-hard).
- `alternating_caps`: letters at even positions upper-cased, marble -> MaRbLe; "upper-case the vowels/consonants" is ruled out (easy).
- `swap_word_halves`: jungle -> glejun; an odd-length word keeps its middle letter in place, honey -> eynho; the query's parity appears in a demo and no single rotation fits (medium).
- `letter_count_as_word`: garden -> six (count the letters, then spell the number; 2-step, medium-hard).
- `nonce_label_by_vowel_count`: three made-up labels for words with one, two or three vowels; 5 demos cover all three, and length, consonant count, first/last letter and similar features are ruled out (made-up rule, hard).

Numbers (int -> int):
- `cube`: x^3 (easy).
- `repeat_each_digit`: 123 -> 112233 (easy).
- `count_distinct_digits`: how many different digits x has; a demo repeats a digit (easy-medium).
- `times_last_digit`: x times its last digit (medium).
- `sum_of_divisors`: sigma(x), x up to 60, with a prime and three composites in the demos (hard).
- `euler_totient`: phi(x), x up to 60, with a prime, three composites and an even number in the demos (hard).
- `minutes_to_hours_minutes`: minutes written as hours and minutes, 135 -> 215; a demo has minutes under 10 whenever the query does (medium-hard).
- `double_then_reverse_digits`: double, then reverse the digits; inputs are never multiples of 5 (2-step, medium-hard).

Sequences (predict the next term):
- `repdigit_growth`: 7, 77, 777, ... (easy).
- `skip_multiples_of_k`: the integers that are not multiples of k (3, 4 or 5) from some start; the shown terms fix k (easy-medium).
- `bounce_between_bounds`: counting up and down between two bounds with a step of 1-3; a peak and a trough are both shown (medium).
- `kth_value_repeated_k_times`: a; b, b; c, c, c; ... with a, b, c, ... an arithmetic progression, starting at the first or second block; two full blocks are shown (medium-hard).
- `multiples_of_either`: the multiples of a or b (pairs such as 3 and 5, 2 and 7) in order; the shown terms fix the pair (hard).
- `n_times_power`: n * 2^n or n * 3^n for consecutive n (hard).
- `sums_of_squares`: 1 + 4 + ... + n^2 for consecutive n, from any n (hard).
- `weighted_two_term_recurrence`: a(n) = p*a(n-1) + q*a(n-2) with (p, q) such as (1, 2), (2, 3), (3, -1), never (1, 1); the shown terms fix p and q among small integers (hard).

## How well-determined the tasks are

Generators reject a task when inputs repeat, when a demo's output equals its
input, when a variation the query needs is not shown in the demos (the examples
above), or, for lists, numbers and several grid families (recolor_by_half,
swap_colors_within_object, shear_rows, reverse_ring_colors, the largest-color
families), when another rule from a confuser set fits every demo but answers the
query differently. For sequences with a hidden parameter (skip_multiples_of_k,
multiples_of_either, weighted_two_term_recurrence) every parameter that fits the
shown terms must give the same next term. Word lists avoid inputs with two common
answers (bear, sheep and saw were left out for that reason).
