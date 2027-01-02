# Blind test set, round 7

Read this only after the scoring run. The library's author should not open
`tasks.jsonl`, `gen.py` or this file before scoring.

Every family here is new: none repeats a rule from rounds 2 to 6, and none is a
re-parameterisation of one.

## Run it (once)

```
/home/trevor/anaconda3/envs/cool/bin/python3 score.py /path/to/library results.jsonl
```

`/path/to/library` is the folder that contains the `icl` package. `score.py` is
round 6's scorer, unchanged (byte-identical). It calls `api.solve(examples, query)`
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

Rebuild the tasks with `python3 gen.py`; the seed is fixed (20270707), so the
file is the same each time (sha256 `ea7bbb27...15c67b5b`). The scorer was
checked on the first 3 tasks, and on the first task of each skill, with a dummy
`icl` package that always refuses; the dummy was then deleted. It has not been
run against the real library. No task repeats an (examples, query) pair from
rounds 2 to 6.

## Counts

690 tasks: 15 per family.

| skill | families | tasks | demonstrations |
|---|---|---|---|
| grids | 12 | 180 | 3 |
| lists | 10 | 150 | 3 or 5 |
| words | 8 | 120 | 3 or 5 |
| numbers | 8 | 120 | 3 or 5 (always 5 for is_prime_flag) |
| sequences | 8 | 120 | none (continue the sequence, 5-9 terms shown) |

All integers in sequences stay below 10^18.

## Families

Grids (values 0-9, every side 3-12):
- `swap_halves`: the left and right halves trade places (or the top and bottom halves; fixed per task); flips, rotations and other cyclic shifts are ruled out (easy).
- `crop_fixed_quadrant`: the output is one fixed quarter of the grid (top-left, top-right, bottom-left or bottom-right) (easy).
- `fill_rows_with_matching_ends`: a row whose first and last cells have the same color is filled with that color; rows with two different end colors or one colored end stay, and the column version is ruled out (easy-medium).
- `drop_shadow`: every colored cell casts a shadow of a fixed color onto the empty cell diagonally below it (down-right or down-left, fixed per task) (easy-medium).
- `recolor_by_orientation`: gray bars and rectangles wider than tall become color A, taller than wide color B; a wide and a tall one with the same cell count appear in the demos, so size does not decide it (medium).
- `center_the_object`: the single object moves so that it sits exactly in the middle of the grid; the demos move it by different amounts in both directions (medium).
- `repeat_object_across`: a small object at one edge is copied across the grid with a one-cell gap for as long as a whole copy fits (rightward or downward, fixed per task); a demo always has room left over for part of a copy (medium-hard).
- `mirror_across_divider`: a full line of one color splits the grid; the picture on one side is mirrored onto the empty side; the picture is never symmetric, so copying it is ruled out (medium).
- `flip_each_object_in_place`: each object is mirrored left-right (or up-down, fixed per task) inside its own bounding box and stays where it is; no object is symmetric under the flip (medium-hard).
- `keep_odd_shape_out`: objects of one color, all but one identical copies; only the different one stays; it has the same cell count, and picking by position or bounding box is ruled out (hard).
- `flip_objects_then_recolor`: each object is mirrored inside its own bounding box, then painted one fixed color (2-step, hard).
- `shadow_then_crop`: the single object casts a diagonal shadow of a fixed color, then the output is the smallest box holding the object and its shadow (2-step, medium-hard).

Lists (small non-negative ints):
- `append_the_sum`: the list with its sum added at the end (easy).
- `collapse_repeated_neighbours`: each run of equal neighbours becomes one element; a value that comes back later stays, so removing all repeats is ruled out (easy).
- `reverse_each_half`: the first half and the second half are each reversed in place (even lengths) (medium).
- `count_even_values`: how many values are even; a demo has a 0 whenever the query does (easy).
- `alternating_sum`: x0 - x1 + x2 - x3 + ...; negative results and even lengths are shown (medium).
- `sort_odd_values_in_place`: the odd values are sorted ascending into the places that held odd values; even values stay put (hard).
- `distinct_values_so_far`: element i becomes the number of different values among the first i+1 elements (hard).
- `move_largest_to_end`: the (unique) largest value moves to the end, the rest keep their order (medium).
- `number_of_runs`: how many runs of equal neighbours there are; collapse the runs, then count (2-step, medium).
- `multiples_of_k_reversed`: keep the multiples of a fixed k (3, 4 or 5), then reverse their order (2-step, medium).

Words (single words, lowercase inputs; all pairs written by hand):
- `country_currency`: japan -> yen, sweden -> krona, peru -> sol (word knowledge, medium).
- `element_symbol`: oxygen -> O, neon -> Ne, gold -> Au; the demos always show a two-letter symbol, a Latin-derived one, and a one-letter one whenever the query has one (word knowledge, medium-hard).
- `adjective_to_adverb`: quick -> quickly, happy -> happily, gentle -> gently, basic -> basically; the query's spelling type appears in a demo (related forms, medium-hard).
- `number_word_doubled`: seven -> fourteen, fifteen -> thirty (number knowledge plus doubling, 2-step, medium).
- `capitalize_last_letter`: garden -> gardeN (easy).
- `first_and_last_letter`: garden -> gn (easy).
- `insert_syllable_after_first_letter`: a made-up two-letter syllable goes after the first letter, plant -> pidlant; a demo starts with two consonants, and the query's kind of start (vowel, one consonant, two consonants) appears in a demo, so "before the first vowel" and similar readings are ruled out (made-up rule, medium-hard).
- `nonce_label_by_double_letter`: two made-up labels, one for words with a doubled letter (coffee, glass) and one for words without; 5 demos; a "no" demo repeats a letter without doubling it, and length, vowel count, first/last letter and single-letter features are ruled out (made-up rule, hard).

Numbers (int -> int):
- `drop_first_digit`: 4721 -> 721; the second digit is never 0 and the demos have different lengths (easy).
- `swap_first_and_last_digit`: 38094 -> 48093; reversing the digits is ruled out (easy-medium).
- `count_trailing_zeros`: 495700 -> 2; a demo has a zero in the middle, so counting all zeros is ruled out (easy-medium).
- `append_digit_sum`: 4249 -> 424919 (medium).
- `plus_digit_product`: 342 -> 342 + 24 = 366; a demo has a zero digit whenever the query does (2-step, medium).
- `is_prime_flag`: 1 for a prime, 0 otherwise, x from 2 to 99; the demos show both answers and an odd composite (medium-hard).
- `alternating_digit_sum`: first digit minus second plus third ..., from the left; a demo has the query's digit-count parity and a negative result (hard).
- `square_then_digit_sum`: the digit sum of x squared (2-step, hard).

Sequences (predict the next term):
- `number_then_its_reverse`: 62, 26, 63, 36, 64, 46, ... (easy).
- `mountain_palindromes`: 2, 232, 23432, 2345432, ... or 9, 989, 98789, ... (easy).
- `fibonacci_like`: each term is the sum of the two before it, from any two starting values (easy-medium).
- `fibonacci_last_digit`: each term is the last digit of the sum of the two before it; a wrap past 10 is shown (2-step, medium-hard).
- `count_without_digit_d`: counting up, leaving out every number that contains a fixed digit d; the shown terms fix the next term over all digits and over "skip multiples of k" (medium).
- `squares_of_primes`: 4, 9, 25, 49, 121, ... from any prime (hard).
- `three_smooth_numbers`: the numbers of the form 2^i * 3^j in order, from any point (hard).
- `perfect_powers`: squares, cubes and higher powers merged in order (..., 100, 121, 125, 128, 144, ...); the shown terms always include a non-square (hard).

## How well-determined the tasks are

Generators reject a task when inputs repeat, when a demo's output equals its
input, when a variation the query needs is not shown in the demos (the examples
above), or, for lists, numbers and most grid families, when another rule from a
confuser set fits every demo but answers the query differently. For
`fibonacci_like` every recurrence p*a(n-1) + q*a(n-2) + c with small integer
p, q and c that fits the shown terms must give the same next term.
