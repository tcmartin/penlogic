# Blind test set, round 5

Read this only after the scoring run. The library's author should not open
`tasks.jsonl`, `gen.py` or this file before scoring.

Every family here is new: none repeats a rule from rounds 2, 3 or 4, and none is
a re-parameterisation of one.

## Run it (once)

```
/home/trevor/anaconda3/envs/cool/bin/python3 score.py /path/to/library results.jsonl
```

`/path/to/library` is the folder that contains the `icl` package. `score.py` is
round 4's scorer, unchanged (byte-identical). It calls `api.solve(examples, query)`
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

Rebuild the tasks with `python3 gen.py`; the seed is fixed (20270527), so the
file is the same each time (sha256 `3d3f659a...0e450b27cc`). The scorer was
checked on the first 3 tasks, and on a grid/list/sequence mix, with a dummy
`icl` package that always refuses; the dummy was then deleted. It has not been
run against the real library.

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
- `erase_color`: one fixed color is deleted everywhere, the other colors stay; a "delete the most (or least) common color" reading is ruled out (easy).
- `dots_to_plus`: each single dot becomes a plus sign (the dot and its 4 neighbours) in its own color, clipped at the edge; a demo always has a dot on the edge (easy).
- `column_header_paint`: the top row holds a color per column; gray (5) cells below take their column's color (medium).
- `bbox_fill`: empty cells inside each object's bounding box get a fixed fill color (medium).
- `checker_fill_rectangles`: solid rectangles become checkerboards, own color at the top-left corner, alternating with a fixed color; other anchors (other corners, global parity) are ruled out by the demos (medium).
- `line_crossings`: full row lines of one color and full column lines of another; each crossing gets a fixed color (medium).
- `continue_row_pattern`: each row starts with a period-2 or period-3 color pattern followed by blanks; the pattern is continued to the end of the row; both periods appear in the demos (medium-hard).
- `slide_to_wall`: a full-height wall of a fixed color; every dot slides sideways along its row until it touches the wall, from both sides (hard).
- `order_recolor_left_to_right`: three objects of one color are recolored by left-to-right order with three fixed colors; ordering by size or by height is ruled out (hard).
- `adopt_marker_color`: gray objects that contain one cell of another color turn entirely into that color; gray objects without one stay gray (hard).
- `header_paint_then_drop_header`: `column_header_paint`, then the header row is removed (2-step, hard).
- `erase_color_then_crop`: scattered noise of a fixed color is deleted, then the output is the bounding box of the one object left; a demo always has noise inside that box (2-step, hard).

Lists (small non-negative ints):
- `sum_of_squares`: sum of the squared values; a single int (2-step, easy-medium).
- `insert_separator`: a fixed value k goes between consecutive elements (easy).
- `mode_value`: the most common value (always unique); a single int (medium).
- `repeat_each_by_value`: each value x written x times, so zeros disappear; a demo always has a zero (medium).
- `rotate_min_to_front`: rotate so the (unique) minimum comes first; the demos show different rotation amounts (medium-hard).
- `longest_run_length`: the length of the longest run of equal neighbours; "most frequent value's count" is ruled out (hard).
- `add_halves_elementwise`: first half plus second half, position by position (even lengths) (medium).
- `zero_separated_sums`: the sums of the stretches between zeros (2-step, hard).
- `sort_by_frequency`: values grouped and ordered by how often they occur, most frequent first (counts always differ) (hard).
- `median`: the middle value after sorting, odd lengths only (2-step, medium-hard).

Words (single words, lowercase inputs; all pairs written by hand):
- `animal_sound`: cow -> moo, lion -> roar, duck -> quack (word knowledge).
- `typical_color`: snow -> white, lemon -> yellow, emerald -> green; demos show at least two colors (word knowledge).
- `verb_to_agent_noun`: teach -> teacher, act -> actor, swim -> swimmer, beg -> beggar; the query's ending type (-er, -or, -ar, doubled consonant, silent e) appears in a demo (related forms, hard).
- `swap_first_last_letter`: garden -> nardeg (easy string rule).
- `uppercase_vowels`: garden -> gArdEn; y stays lowercase, and a demo has a y whenever the query does (easy).
- `reduplicate_onset`: copy the letters up to and including the first vowel to the front, plant -> plaplant, apple -> aapple; the query's onset type (none, one consonant, a cluster) appears in a demo (made-up rule, hard).
- `agent_noun_then_plural`: teach -> teachers (2-step, hard).
- `reverse_then_capitalize`: table -> Elbat (2-step, medium).

Numbers (int -> int):
- `triangular_number`: x(x+1)/2 (easy-medium).
- `remove_zero_digits`: 102030 -> 123; every input has a zero (easy).
- `integer_square_root`: floor of the square root (medium).
- `count_even_digits`: how many digits are even (0 counts); a demo has a zero digit whenever the query does (medium).
- `fibonacci_nth`: F(x) with F(1) = F(2) = 1, x up to 40 (medium-hard).
- `largest_power_of_two_at_most`: the largest power of 2 not above x (hard).
- `count_primes_up_to`: how many primes are <= x; a demo is prime whenever the query is (hard).
- `sum_of_squared_digits`: 123 -> 1 + 4 + 9 = 14 (2-step, medium-hard).

Sequences (predict the next term):
- `grow_by_half_rounding_down`: each term is the previous plus half of it, rounded down (medium-hard).
- `count_in_base_k`: counting in base 2-5, written with decimal digits, from any start; a carry is shown (hard).
- `self_power`: n^n for consecutive n (hard).
- `add_consecutive_primes`: the differences are consecutive primes (hard).
- `consecutive_composites`: the composite numbers in order from some start (hard).
- `power_plus_index`: k^n + n for consecutive n, k = 2 or 3 (hard).
- `digit_sums_of_counting`: the digit sums of consecutive integers; a drop (carry) is shown (medium).
- `reversed_counting`: consecutive integers written backwards (20 -> 2); a wrap past a multiple of 10 is shown (medium-hard).

## How well-determined the tasks are

Generators reject a task when inputs repeat, when a variation the query needs is
not shown in the demos (the examples above), or, for lists, numbers and several
grid families (erase_color, checker_fill_rectangles, order_recolor_left_to_right),
when another rule from a confuser set fits every demo but answers the query
differently. Word lists avoid words with two common answers (dog and frog were
left out of `animal_sound` for that reason).
