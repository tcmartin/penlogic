# Blind test set, round 4

Read this only after the scoring run. The library's author should not open
`tasks.jsonl`, `gen.py` or this file before scoring.

Every family here is new: none repeats a round-2 or round-3 rule, and none is a
re-parameterisation of one.

## Run it (once)

```
/home/trevor/anaconda3/envs/cool/bin/python3 score.py /path/to/library results.jsonl
```

`/path/to/library` is the folder that contains the `icl` package. `score.py` is
round 3's scorer, unchanged (byte-identical). It calls `api.solve(examples, query)`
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

Rebuild the tasks with `python3 gen.py`; the seed is fixed (20270419), so the
file is the same each time (sha256 `bac165ea...a7f2ffbe`). The scorer was
checked on 3 tasks, and on a grid/word/sequence mix that runs the warm-up, with a
dummy `icl` package that always refuses; the dummy was then deleted.

## Counts

690 tasks: 15 per family.

| skill | families | tasks | demonstrations |
|---|---|---|---|
| grids | 12 | 180 | 3 |
| lists | 10 | 150 | 3 or 5 |
| words | 8 | 120 | 3 or 5 |
| numbers | 8 | 120 | 3 or 5 |
| sequences | 8 | 120 | none (continue the sequence, 5-9 terms shown) |

All integers in sequences stay below 10^18.

## Families

Grids (values 0-9, every side 3-12):
- `invert_figure_ground`: a grid with one color on black; that color and black swap. The color differs in every pair (easy).
- `self_kronecker`: a 3x3 one-color pattern becomes 9x9; each colored cell turns into a copy of the whole pattern, each blank cell a blank 3x3 block (medium).
- `halo_objects`: every empty cell touching an object, diagonals included, gets a fixed halo color (medium).
- `most_common_color_fill`: the output has the input's shape, filled with the most common non-zero color; a demo always shows black outnumbering it (easy-medium).
- `clear_border_objects`: objects that touch the grid edge are deleted, the rest stay; size does not decide it (medium-hard).
- `keep_mirror_symmetric`: only left-right mirror-symmetric objects stay; the demos include a kept object that is not up-down symmetric and a deleted one that is (hard).
- `fullest_panel`: 2-3 panels split by gray (5) lines; the output is the panel with the most colored cells, not the one with the most colors (hard).
- `color_histogram`: one row per color, most frequent first, each row a left-aligned run as long as that color's cell count, padded with black (hard).
- `block_majority_downscale`: a grid of k x k blocks (k = 2 or 3, fixed per task) with stray noise cells; each block becomes its majority color, black included (hard).
- `fullest_panel_then_geom`: the fullest panel, then a fixed rotation or flip (2-step, hard).
- `keep_symmetric_then_recolor`: keep the left-right symmetric objects and paint them a fixed color (2-step, hard).
- `clear_border_crop_invert`: delete the objects touching the edge, crop to the one object left, then swap its color with black inside the crop (3-step, hard).

Lists (small non-negative ints):
- `index_of_max`: 0-based position of the largest value (unique maximum); a single int.
- `next_greater_element`: each value replaced by the first later value that is strictly larger, or -1 (hard).
- `sum_at_even_positions`: sum of the elements at positions 0, 2, 4, ...; a single int.
- `keep_only_repeated`: keep every element whose value occurs more than once, in order (medium-hard).
- `mirror_to_palindrome`: append the list reversed without repeating the last element (`xs + xs[-2::-1]`).
- `multiply_by_length`: each element times the length of the list; lengths vary across demos (hard).
- `zeros_to_end`: zeros moved to the end, other values keep their order.
- `local_maxima_indices`: positions of elements strictly larger than both neighbours; ends never count, and the demos show a large end value (hard).
- `drop_min_max_then_sum`: drop the smallest and largest value (both unique), sum the rest (2-step).
- `even_positions_reverse_double`: take positions 0, 2, 4, ..., reverse, double each (3-step, hard).

Words (single words, lowercase inputs; all pairs written by hand):
- `synonym`: couch -> sofa, shut -> close, weep -> cry (word knowledge).
- `part_to_whole`: petal -> flower, hilt -> sword, rung -> ladder (word knowledge).
- `kind_to_category`: trout -> fish, wrench -> tool, october -> month; the query's category appears once in the 5 demos, which span at least three categories (word knowledge).
- `noun_to_adjective`: danger -> dangerous, salt -> salty, hero -> heroic; the demos show at least three different endings (related forms, hard).
- `double_each_letter`: plant -> ppllaanntt (easy string rule).
- `sort_letters`: letters in alphabetical order, garden -> adegnr; a demo repeats a letter whenever the query does.
- `vowel_echo_nonce`: after each vowel add a made-up consonant (fixed per task) and the vowel again, forest -> fozorezest; every query vowel appears in a demo (made-up rule, hard).
- `category_then_uppercase`: the category, upper-cased, salmon -> FISH (2-step).

Numbers (int -> int):
- `count_digits`: number of decimal digits (easy).
- `factorial`: x! for x from 0 to 10.
- `round_to_nearest_ten`: no value ends in 5; demos round both up and down.
- `largest_prime_factor`: queries are composite (hard).
- `next_prime_above`: the smallest prime strictly greater than x; a demo starts from a prime (hard).
- `gcd_with_k`: gcd(x, k) for a fixed k in {12, 18, 20, 24, 30, 36, 40, 42, 60}; the demos show at least four different outputs (hard).
- `max_digit_times_min_digit`: largest digit times smallest digit; a demo has a zero digit whenever the query does (2-step).
- `kaprekar_step`: digits sorted high-to-low minus digits sorted low-to-high (3- and 4-digit numbers, both shown) (3-step, hard).

Sequences (predict the next term):
- `look_and_say`: read the previous term aloud (1, 11, 21, 1211, ...), starting from a single digit (hard).
- `square_previous_plus_c`: each term is the previous one squared plus c, c in {-3, ..., 3} without 0 (hard).
- `product_of_previous_two`: each term is the product of the two before it (hard).
- `consecutive_palindromes`: the palindromic numbers in order from some start; the shown terms never have a constant difference (hard).
- `concatenated_counting`: 1, 12, 123, ... or 9, 98, 987, ..., starting from any digit.
- `ruler_function`: a * (1 + the number of times 2 divides n) + b for n = 1, 2, 3, ... (1, 2, 1, 3, 1, 2, 1, 4 scaled and shifted); 7-9 terms shown (hard).
- `interleaved_squares_cubes`: n^2, n^3, (n+1)^2, (n+1)^3, ... or cubes first, from n = 1 to 4.
- `digit_sum_equals_k`: the numbers whose digits add up to k (k from 2 to 9), in order; the shown terms never have a constant difference (hard).

## How well-determined the tasks are

Generators reject a task when inputs repeat, when a variation the query needs is
not shown in the demos (the examples above, plus: every demo pair of
`invert_figure_ground` uses its own color, panel winners sit in different places,
histogram orders differ from color order, odd and even list lengths, -1 values
before the last position, a triple repeat in `keep_only_repeated`, prime and
large-gap demos for `next_prime_above`), or, for lists, numbers, symmetric-object
families, panels, histograms, block downscaling and `most_common_color_fill`,
when another rule from a confuser set fits every demo but answers the query
differently. Word lists avoid words with two common answers.
