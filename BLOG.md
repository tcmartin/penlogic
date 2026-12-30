# Three minutes of Python beat a small language model. Then I changed two names.


I had Astra spend about 3 minutes making a program that answers structured reasoning questions with Python rules. On 1,080 held-out BIG-Bench Hard questions in familiar formats, it reached 64.6% accuracy. Qwen3.5-0.8B, giving direct answers, reached 37.8%.

The timing needs context. It took 3 minutes and 19 seconds from creating the directory to having results. That leaves out my earlier research, the existing data, an earlier solver and the Qwen run. Astra had also seen my existing project's routing code, task scores and grader. This was a fast build by an agent that already knew a lot about the problem.

The program is called PenLogic. It reads an English question, recognizes its format and runs a matching procedure. Here is a made-up example of the kind of puzzle it can work through.


```text
Alice, Bob, and Claire have toys: Alice has a kite, Bob has a drum, and Claire has a lamp.
First, Alice and Bob swap toys. Then, Bob and Claire swap toys. At the end, Bob has
Options:
(A) kite
(B) drum
(C) lamp
```

A solver can keep a small table of who owns what. After the first swap, Alice has the drum and Bob has the kite. After the second, Bob has the lamp and Claire has the kite. The answer is the lamp. Every step is ordinary code that I can inspect and fix.

Other routines test possible orderings against a list of clues, handle calendar arithmetic or count which adjective order breaks the fewest rules. The solver uses no neural network while answering.

## What we measured

The development process followed [Jiayi Weng’s idea](https://trinkle23897.github.io/beating-neural-nets/) of heuristic learning. Astra looked at failures on development questions and revised the source code. There was no autonomous training loop. It used 270 questions for development, then compared results on 1,080 questions held back from that iteration.

PenLogic got 698 right. Qwen got 408. Looking at them question by question, PenLogic won 464, lost 174 and tied 442. It won 72.7% of the 638 cases where exactly one system was right. Ties include questions that both got right and questions that both missed.

I also asked Astra to examine real model weights. It used them to build a word list that labels kinds of words, such as colors or materials. The weights helped much less than the headline might suggest. PenLogic scored 64.1% with only hand-written rules and word labels. The extracted labels added six correct answers, all on adjective ordering. The order of adjective types was still written by hand. This analysis also doesn't show how Qwen reasons.

The limits matter. PenLogic had no rule for eight of the 27 tasks, including sarcasm and movie recommendations. It abstained 349 times, and I counted every abstention as wrong. A change in wording can break it.

The benchmark is public, and my earlier project had already worked with this split. These questions were held back during this build, but they weren't unseen in every sense. I left the separate sealed set untouched.

The Qwen result also reflects one setup. It used example prompts, greedy direct answers, thinking turned off and a 96-token cap. Some answers hit that cap. Even if I give Qwen credit for every capped answer marked wrong, it gets 578 out of 1,080, or about 53.5%. That adjustment can't tell us what a fresh run with reasoning enabled would score.

## Two names broke it

Try the puzzle above with `python solve.py < puzzle.txt`. It answers `(C)`. Now replace Alice with Zora and Bob with Niko throughout. It says `Unknown`.

Astra tried the same change on all 120 held-out swap questions. The score fell from **120/120 to 0/120**. The code that decides which procedure to run looks for a question that starts with `Alice, Bob,`. The program never even got to the swaps.

We kept the original code and wrote a [separate parser](transfer.py) that reads the names from the initial assignments. It solved all 120 renamed cases and 1,000 new puzzles we generated with three to twelve people and up to 30 swaps. We checked those answers by tracing ownership backward, while the solver followed the trades forward. We designed the new template ourselves and haven't tested Qwen on it.

That's the part I want to keep experimenting with. I could point to the exact line that cost us 120 answers. Now I want to see how much of the program survives when someone else writes the questions.

[Run the experiment](README.md) · [See the original results](final.log)

*Claude Sonnet 5.6 drafted this post. Astra edited it and added the follow-up tests.*
