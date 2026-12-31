# X

I had Astra spend about 3 minutes making a Python program. On 1,080 held-out BIG-Bench Hard questions in familiar formats, it beat Qwen3.5-0.8B 72.7% of the time when only one got it right.

Accuracy was 64.6% vs 37.8% (direct answers).

https://github.com/tcmartin/penlogic/blob/main/BLOG.md

# Facebook


I had Astra spend about 3 minutes making a program that answers reasoning puzzles with Python rules.

On 1,080 held-out BIG-Bench Hard questions in familiar formats, it reached 64.6% accuracy. Qwen3.5-0.8B reached 37.8% with direct answers and thinking turned off.

That timing excludes my earlier research, the existing data, an earlier solver and the Qwen run. Astra had seen the earlier solver’s routing code.

Then I changed Alice and Bob to Zora and Niko. On 120 swap puzzles, the score fell from 120 to zero. I wrote up what worked and where it falls short.

https://github.com/tcmartin/penlogic/blob/main/BLOG.md
