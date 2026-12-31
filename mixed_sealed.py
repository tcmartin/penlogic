"""Sealed mixed-skill test: 60 questions that each need two or more skills combined.

Written without seeing the composer code or the earlier test questions. Each case is a list of
user turns; the final reply passes if it contains one of the expected strings (case-insensitive).
A nested list means every string in it must appear.
"""

CASES = [
    # ---------------------------------------------------------------- two skills
    ("memory+text", ["Hey, I'm Ruairi.", "How many letters are in my name?"], ["6", "six"]),
    ("memory+text", ["Originally I'm from Cochabamba, but I've lived in Leeds for years.",
                     "What's the place I'm originally from, spelled backwards?"], ["abmabahcoc"]),
    ("memory+text", ["I work as a cartographer.", "How many vowels are in my job?"], ["4", "four"]),
    ("memory+text", ["My favourite fruit is the persimmon.",
                     "How many times does the letter m show up in my favourite fruit?"], ["2", "two"]),
    ("memory+math", ["I am 58 years old.", "What do you get if you take my age away from 100?"], ["42"]),
    ("memory+math", ["Good afternoon. My name is Odalys and I am 37 years old.",
                     "Please multiply my age by 4 and subtract 9."], ["139"]),
    ("memory+number", ["My favourite number is 486.",
                       "Is my favourite number even or odd? Also, what do its digits add up to?"], [["even", "18"]]),
    ("memory+dates", ["My birthday is 14 August.",
                      "What day of the week does my birthday land on in 2031?"], ["thursday"]),
    ("memory+words", ["My favourite word is serene.",
                      "Which of these means the same as my favourite word: noisy, calm or bitter?"], ["calm"]),
    ("story+text", ["Ingvild journeyed to the cellar. Tobiah went to the orchard. Ingvild moved to the attic. "
                    "Tobiah travelled to the cellar. Where is Ingvild? Write the room backwards."], ["citta"]),
    ("story+memory", ["My name is Mireille.",
                      "Mireille went to the greenhouse. Ondrej went to the garage. Mireille picked up the trowel. "
                      "Ondrej journeyed to the greenhouse.",
                      "Where am I right now?"], ["greenhouse"]),
    ("story+tools", ["@tool get_task {\"assignee\": \"Wilhelmina\", \"item\": \"ledger\"}",
                     "Wilhelmina went to the archive. Wilhelmina picked up the ledger. Wilhelmina went to the vestibule. "
                     "Where is the item named in the task?"], ["vestibule"]),
    ("story+math", ["Henrietta picked up the lantern. Henrietta went to the bakery. Henrietta picked up the kettle. "
                    "Kasimir went to the bakery. Henrietta gave the kettle to Kasimir. "
                    "How many things is Henrietta holding? Add 10 to that."], ["11", "eleven"]),
    ("math+number", ["Write the answer to (17 + 8) * 3 in words, please."], ["seventy-five", "seventy five"]),
    ("math+number", ["what's (48 / 6) * 13, and is that a multiple of 4?"], [["104", "yes"]]),
    ("lists+math", ["[2, 5] -> [5, 2], [7, 1, 9] -> [9, 1, 7]. Using the same rule on [4, 8, 15, 16], "
                    "take the first number of the result and multiply it by 3."], ["48"]),
    ("lists+number", ["[3, 4] -> [9, 16], [1, 5, 2] -> [1, 25, 4]. What does [6, 7] become, "
                      "and is the sum of the result odd or even?"], [["36", "49", "odd"]]),
    ("dates+math", ["How many days are there between 9 January 2029 and 1 May 2029? Divide that by 7."],
     ["16", "sixteen"]),
    ("dates+text", ["Which weekday is 25 December 2030? Spell it backwards."], ["yadsendew"]),
    ("dates+number", ["How many days are there from 2 February 2027 to 1 March 2027, and is that number even or odd?"],
     [["27", "odd"]]),
    ("tools+math", ["@tool get_order {\"order_id\": 8812, \"quantity\": 7, \"unit_price\": 13}",
                    "What does that order cost in total?"], ["91"]),
    ("tools+dates", ["@tool get_booking {\"check_in\": \"2028-06-11\", \"check_out\": \"2028-06-29\"}",
                     "How many nights is that stay?"], ["18", "eighteen"]),
    ("tools+memory", ["I live in Mombasa.",
                      "@tool weather {\"city\": \"Mombasa\", \"humidity\": 78, \"condition\": \"cloudy\"}",
                      "What's the weather condition in my home city right now?"], ["cloudy"]),
    ("tools+words", ["@tool thesaurus_hint {\"word\": \"rapid\", \"options\": [\"sluggish\", \"quick\", \"heavy\"]}",
                     "Which of the options is a synonym of the word in that result?"], ["quick"]),
    ("logic+math", ["Each of these people either always tells the truth or always lies. Odalys always tells the truth. "
                    "Odalys says Fenwick lies. Fenwick says Gisela lies. How many of the three tell the truth? "
                    "Multiply that by 5."], ["10", "ten"]),
    ("logic+memory", ["My name is Thandiwe, and I always tell the truth.",
                      "Everyone here either always tells the truth or always lies. I say that Pieter is a liar. "
                      "Pieter says Ama is a liar. Does Ama tell the truth?"], ["yes"]),
    ("words+text", ["Pick the synonym of 'enormous' out of: tiny, gigantic, fragile. How many letters does it have?"],
     ["8", "eight"]),
    # ---------------------------------------------------------------- three skills
    ("chain3", ["My name is Bartholomew.",
                "Count the letters in my name, multiply by 7, then subtract the number of vowels in my name."], ["73"]),
    ("chain3", ["My birthday is 3 May.",
                "What weekday is my birthday in 2029? Give me the day in capital letters."], ["THURSDAY"]),
    ("chain3", ["Kasimir went to the boathouse. Kasimir picked up the oar. Kasimir travelled to the meadow. "
                "Where is the oar? How many vowels are in that place, and is that number even or odd?"],
     [["3", "odd"], ["three", "odd"]]),
    ("chain3", ["Work out 23 * 19 - 300. Add up the digits of the result, write that sum as a word, "
                "and tell me how many letters the word has."], ["6", "six"]),
    ("chain3", ["[1, 2, 3] -> [3, 4, 5]; [10, 20] -> [12, 22]. Apply this to [5, 9, 14], add up the result, "
                "and subtract 6. Is what you get a multiple of 7?"], [["28", "yes"]]),
    ("chain3", ["Count the days between 1 March 2027 and 18 April 2027, add up the digits of that count, "
                "and multiply by 5."], ["60"]),
    ("chain3", ["@tool cart_summary {\"subtotal\": 245, \"shipping\": 18, \"discount\": 30}",
                "Subtotal plus shipping minus discount: what is it, and is it odd or even?"], [["233", "odd"]]),
    ("chain3", ["My name is Yusra.",
                "@tool get_profile {\"user\": \"Yusra\", \"nickname\": \"stardrift\", \"followers\": 312}",
                "Give me my nickname from the profile spelled backwards, and tell me how many letters it has."],
     [["tfirdrats", "9"], ["tfirdrats", "nine"]]),
    ("chain3", ["Choose the word that means 'tired' from this list: exhausted, cheerful, swift. "
                "Multiply its number of letters by 6."], ["54"]),
    ("chain3", ["My name is Oyelaran.",
                "Oyelaran went to the chapel. Oyelaran picked up the hymnal. Oyelaran journeyed to the scullery. "
                "Oyelaran dropped the hymnal. Oyelaran went to the loft.",
                "Where did I leave the hymnal? Write the place in upper case."], ["SCULLERY"]),
    ("chain3", ["Three people: Anselm, Brigida and Cosmo. Each one always tells the truth or always lies. "
                "Anselm tells the truth. Brigida says Anselm lies. Cosmo says Brigida lies. "
                "Count the truth-tellers, cube that number, and say whether the cube is even or odd."],
     [["8", "even"], ["eight", "even"]]),
    ("chain3", ["My favourite number is 73.",
                "Write my favourite number in words and count the letters in it, ignoring spaces and hyphens."],
     ["12", "twelve"]),
    ("chain3", ["What day of the week is 1 January 2033? How many letters does that day's name have, "
                "and is that count even or odd?"], [["8", "even"], ["eight", "even"]]),
    ("chain3", ["@tool get_event {\"name\": \"launch\", \"date\": \"2032-09-17\"}",
                "Which weekday is the event on? Reverse the weekday's name for me."], ["yadirf"]),
    ("chain3", ["[1, 2] -> [2, 4] and [5, 3, 0] -> [10, 6, 0]. What do you get for [11, 4]? "
                "Then add the number of letters in the word harbour to the largest number in that result."], ["29"]),
    ("chain3", ["I'm Tobiah and I'm 44 years old.",
                "Take my age, add 19, and tell me the result and whether it's a multiple of 9."], [["63", "yes"]]),
    ("chain3", ["Ondrej picked up the anchor. Ondrej went to the dock. Ondrej gave the anchor to Wilhelmina. "
                "Wilhelmina picked up the rope. Wilhelmina travelled to the shed. How many objects does Wilhelmina "
                "have? Multiply that by 13 and write the result in words."], ["twenty-six", "twenty six"]),
    ("chain3", ["I dislike the word begin.",
                "Which of these is a synonym of the word I dislike: start, halt, finish? Spell it backwards."],
     ["trats"]),
    ("chain3", ["@tool witness_log {\"honest\": \"Ravi\"}",
                "Each person always tells the truth or always lies, and the log names one honest person. "
                "Ravi says Siobhan lies. Siobhan says Tomasz lies. How many of Ravi, Siobhan and Tomasz "
                "tell the truth? Square that number."], ["4", "four"]),
    ("chain3", ["My birthday is 20 November.",
                "How many days are there from 1 November 2027 to my birthday in 2027? Multiply by 3."], ["57"]),
    ("chain3", ["Spell out the result of 9 * 9 + 9 as a word, then count the letter n in it."], ["2", "two"]),
    ("chain3", ["Which word means 'shout': yell, whisper or mumble? How many letters does it have, "
                "and is that count odd or even?"], [["4", "even"], ["four", "even"]]),
    ("chain3", ["@tool scores {\"player\": \"Delphine\", \"rounds\": [31, 18, 44, 27]}",
                "What's the sum of Delphine's rounds, minus her best round?"], ["76"]),
    ("chain3", ["I love pistachios but I can't stand olives.",
                "How many letters are in the food I can't stand, times 4?"], ["24"]),
    # ---------------------------------------------------------------- four skills
    ("chain4", ["My name is Ferdinand.",
                "Each of us always tells the truth or always lies. Ferdinand tells the truth. Ferdinand says Lucia "
                "lies. Lucia says Marco tells the truth. Marco says Nadia lies. How many of Lucia, Marco and Nadia "
                "tell the truth? Add that to the number of letters in my name."], ["10", "ten"]),
    ("chain4", ["I'm 12 years old.",
                "Rosalind picked up the compass. Rosalind went to the lighthouse. Rosalind dropped the compass. "
                "Emeric went to the lighthouse. Emeric picked up the compass. Emeric moved to the quarry.",
                "Where is the compass? Multiply the number of letters in that place by my age."], ["72"]),
    ("chain4", ["My birthday is 9 July.",
                "Find the weekday of my birthday in 2030, count the letters in that weekday, and tell me whether "
                "the count is a multiple of 3."], [["7", "no"], ["seven", "no"]]),
    ("chain4", ["@tool invoice {\"hours\": 12, \"rate\": 35, \"fee\": 15}",
                "Hours times rate plus fee. Take the digit sum of that, write it out as a word, and tell me "
                "how many letters that word has."], ["6", "six"]),
    ("chain4", ["[4, 9] -> [9, 4], [1, 2, 3] -> [3, 2, 1]. Apply that rule to [30, 13, 1], multiply the first two "
                "numbers of the result, write that number in words, and count the vowels (a, e, i, o, u) in it."],
     ["3", "three"]),
    ("chain4", ["My birthday is 12 March.",
                "@tool next_trip {\"departure\": \"2029-01-30\"}",
                "How many days after my trip's departure date is my birthday in 2029? Then double it."], ["82"]),
    ("chain4", ["My favourite word is angry.",
                "From furious, gentle and sleepy, pick the synonym of my favourite word, count its letters, "
                "and give me the count as a word."], ["seven"]),
    ("chain4", ["@tool assignment {\"courier\": \"Bertrand\", \"package\": \"parcel\"}",
                "Bertrand went to the depot. Bertrand picked up the parcel. Bertrand travelled to the harbour. "
                "Bertrand gave the parcel to Lavinia. Lavinia went to the market.",
                "Where is the package from the assignment now? Multiply the number of letters in that place by 9."],
     ["54"]),
    ("chain4", ["I am 16 years old.",
                "[2, 3] -> [12, 13], [5, 0, 7] -> [15, 10, 17]. Apply that rule to the list [my age, 4], "
                "add up the result, divide that sum by 5, and tell me whether the answer is even or odd."],
     [["8", "even"], ["eight", "even"]]),
]
