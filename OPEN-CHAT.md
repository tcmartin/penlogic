# Reading and writing in PenLogic

Both `python3 -S chat.py` and `python3 -S chat.py --serve 18090` use these routes.
The HTTP client must send the prior turns. Requests with tools still go through
the original dispatcher. No network or neural runtime is required.

Try these messages, one per turn.

```text
Passage: Kira planted wheat. Jo picked apples. Question: Who picked apples?
Summarize in one sentence: The river flooded. The bridge closed. Traffic moved to the ferry.
Write me a short poem about the sea.
Who was Ada Lovelace?
When was she born?
Who was born first, Alan Turing or Ada Lovelace?
```

The last three require the article files described below. For explicit questions
about a JSON field in past tool results, the reader can compute a sum, mean,
extrema or change if the field is unambiguous. Only tool-role messages count.
Short poems use a small grammar. Summaries select existing sentences.

## Adding a private collection

```sh
echo '[{"label":"Handbook","text":"The Zephyr office opens at noon."}]' | python3 -S passage_store.py notes.sqlite
PENLOGIC_NOTES="$PWD/notes.sqlite" python3 -S chat.py
```

Ask “When does the Zephyr office open?” Adding a conflicting passage with the
same label rolls back the batch. Different labels can compete in retrieval.
Anyone who can chat with a server using that collection may see its contents.

## Optional local reference library

The checkout contains code and a trained sentence ranker. Data stays on the
operator's machine. Article shards are UTF-8 files with headers like
` = Ada Lovelace = ` followed by two newlines. Keep the underlying files
unchanged after indexing. The FTS5 index covers titles and the first 500 bytes
of each body. The optional C directories are fixed-size little-endian Linux
indexes for exact lookup. Pass consecutive shards in order starting at zero.

```sh
export PENLOGIC_WIKI=/path/to/shards PENLOGIC_MORE=/path/to/extra
python3 -S library_index.py "$PENLOGIC_WIKI" ../library.sqlite
gcc -O3 -Wall title_index.c -o ../build_titles
../build_titles ../primary.idx "$PENLOGIC_WIKI"/shard[0-2].txt
../build_titles ../extra.idx "$PENLOGIC_MORE"/more[0-7].txt
```

Override file locations with PENLOGIC_INDEX, PENLOGIC_PRIMARY and PENLOGIC_TITLES.
Local snapshots may be dated or incomplete. Article links credit Wikipedia
contributors. Reuse of Wikipedia excerpts is subject to [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/).
The links identify articles, not exact historical revisions.

## What the reader learned

Use the [SciQ](https://huggingface.co/datasets/allenai/sciq) training parquet
with PyArrow and scikit-learn to reproduce the fit.

```sh
python train_reader.py sciq-train.parquet
python passage_store.py --science sciq-train.parquet
python3 -S -m unittest test_reader
python3 -S golden.py
python3 -S open_eval.py
```

A hash of normalized support text partitions examples before fitting. We kept
one question per eligible passage with at least two sentences and an answer
string in some but not all of them. The tree ensemble trained on 6,186 passages.
On 1,569 withheld passages it ranked an answer-containing sentence first 1,369
times (87.3%). Token overlap got 1,290 (82.2%) and the first sentence got 813.
The passage was supplied. This does not measure open-domain answer accuracy.
The optional science collection excludes the withheld hash bucket and contains
8,268 passages. PENLOGIC_SCIENCE overrides the path to that database.

The diagnostic in open_eval.py checks for expected terms and includes made-up
subjects. An extract can mention the right term while answering a different
question. Inspect the actual sentences before drawing conclusions.

## Workspace checks

In a paired run on the local workspace, bypassing the new chat wrapper gave
155 passes, one wrong answer and 12 refusals. Enabling the wrapper gave 159
passes, one wrong answer and eight refusals. The public adaptive-chat branch
uses an older dispatcher and its separate log reports two wrong answers.

On the handwritten open questions, 13 of 25 responses matched an expected
term, three missed and nine declined. All six invented subjects were declined.
One hit described a project named haikU instead of defining the poem. Another
response confused the two world wars. This reader still needs better checks
that a sentence actually answers the question.
