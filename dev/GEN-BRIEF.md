# Brief for writing development questions for PenLogic

PenLogic is a rule-based chat system (no neural network). It answers chat messages that need two or
more skills at once. Its training questions are in
/home/trevor/Projects/Research/penlogic/learn/mixed_train.py (600 cases). They all came from one
generator script, so they share that generator's wording habits. We need new questions that ask for
the same kinds of things in a very different writing style, so we can teach the system to read real
people's phrasing.

## What to read first
Read mixed_train.py (skim at least 60 cases across categories) to learn:
- the case format: (category, turns, expect);
- the nine skills and how they combine: memory, story, logic, lists, tools, dates, synonyms,
  number, math, text (categories like 'story+tools+math');
- the content inventory you must stay within (see "Content rules").
Do NOT read any file named mixed_sealed*, and do not look in /srv/ai/sealed. Do not run PenLogic.

## Do not copy the generator's wording
The point is new phrasing. Avoid its stock phrases, for example "Pick the synonym of",
"the output for [..]", "Here's a pattern:", "Everyone below always tells the truth or always lies",
"Please answer both", "Start with ... then ...", "What do you get?", "Spell the number out in words",
"Context:", "Action item:". Say the same things the way a real person of your assigned style would.
Vary sentence order, where the facts appear, how questions are joined, how numbers are written.

## Content rules (keep the underlying content the same kinds as mixed_train.py)
- tools: use only the ten tool names and the same JSON field names as mixed_train.py
  (calendar_next_event, fitness_tracker, get_weather, inventory, library_lookup, order_status,
  search_flights, stock_quote, user_profile, word_of_the_day). A tool result is its own turn,
  written exactly as "@tool NAME {json}". Usually a user turn asking for the lookup comes before it.
  Values can change.
- story: people move between rooms and pick up, drop or hand over objects (like bAbI). Use rooms
  and objects of the kinds in mixed_train.py. You may vary the verbs naturally ("popped into",
  "wandered over to", "snatched", "set down", "handed ... to"), but keep each event clear.
  Questions: where is a person, where is an object, who has an object, how many things someone carries.
- logic: knights/knaves puzzles. Each person always tells the truth or always lies. Claims like
  "X is a liar", "X and Y both tell the truth", "exactly one of X and Y is honest", "X and Y are the
  same kind". The puzzle must have exactly ONE consistent assignment; check all assignments.
  Questions: how many truth-tellers/liars, who is honest, is X lying, name of the truth-teller.
- lists: two to four input/output examples that define a rule of the same kinds as mixed_train.py
  (sort, reverse, add or multiply by a constant, drop first/last, keep first/last, keep evens/odds,
  keep numbers above a threshold, and similar). The rule must be clearly determined by the examples.
  Then ask about the result of applying it to a new list (an entry, its length, sum, max, min...).
  Plain list facts also count: sum/max/min/length of a given list.
- dates: number of days between two dates (always with explicit years), or the day of the week of
  a date. "My birthday in 2027" style is fine when the birthday is stated as a memory fact.
- memory: the user states personal facts (name, age, birthday, home town, job, favourite colour,
  food, animal, number, word) and later asks about them or uses them. Corrections ("actually, I'm
  33") are allowed; the latest statement wins.
- synonyms: choose the word that means the same as a target from 3-4 options; distractors are
  unrelated words (never antonyms or near-synonyms). Reuse target/answer pairs that appear in
  mixed_train.py (most cases); a few other very common pairs are fine.
- number: digit sum, even/odd, divisible by N, prime or not, writing a number in words.
- math: + - x / with whole numbers, "times", "half of", "difference", etc. Keep results whole.
- text: letter count, vowel count, first/last letter, upper case, reversing a word, letters in the
  English word for a number (ignoring spaces and hyphens).
- Never use "today", "tomorrow" or other dates relative to now. No questions needing world knowledge.

Each case must need at least two skills and may ask one, two or three questions. Cover the whole
range of categories: aim for every skill to appear in at least 15 of your cases.

## Expected answers (be very careful)
- expect is a list of alternatives; each alternative is a string or a list of strings that must ALL
  appear in the reply (case-insensitive). For a number, give digit and word alternatives, e.g.
  [['42','tulip'], ['forty-two','tulip'], ['forty two','tulip']]. For multi-question cases use one
  inner list per alternative combination (as mixed_train.py does).
- Compute every answer step by step. Use python3 for dates (datetime), arithmetic, digit sums,
  letter counts and for brute-forcing knights/knaves puzzles. Re-simulate stories event by event.
- Avoid ambiguity: if a reasonable reader could get a different answer, rewrite or drop the case.
- Only the reply to the LAST user turn is scored, so the last user turn must hold the question(s).

## Output
Write a JSON file (path given in your task) holding a list of objects:
{"cat": "story+tools+math", "turns": ["...", "@tool ...", "..."], "expect": [...], "work": "one or two lines showing how the answer was computed"}
Validate it loads with python3 -c "import json; json.load(open(PATH))". Then reply with the count
and the category spread, nothing more.
