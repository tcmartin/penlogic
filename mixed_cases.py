"""Questions that need two or more PenLogic modules working together.

Written before the composer that answers them. Each case is a list of user turns; the final
reply passes if it contains one of the expected strings (case-insensitive).
"""

CASES = [
    # memory + text operations
    ("memory+text", ["My name is Priyanka.", "How many letters are in my name?"], ["8", "eight"]),
    ("memory+text", ["I live in Minneapolis.", "Spell the city I live in backwards."], ["silopaennim"]),
    ("memory+text", ["My favorite color is turquoise.", "How many e's are in my favorite color?"], ["1", "one"]),
    ("memory+text", ["My name is Sam.", "Write my name in capital letters."], ["SAM"]),
    # memory + arithmetic
    ("memory+math", ["I am 34 years old.", "How old will I be in 12 years?"], ["46"]),
    ("memory+math", ["I am 29 years old.", "What is my age times 3?"], ["87"]),
    ("memory+math", ["My birthday is March 3.", "My name is Lee.", "How many letters are in my name plus my age if I am 40?"], ["43"]),
    # story + text / arithmetic
    ("story+text", ["Mary went to the kitchen. John went to the garden. How many letters are in the place where Mary is?"], ["7", "seven"]),
    ("story+text", ["Bill travelled to the office. What is the room Bill is in, spelled backwards?"], ["eciffo"]),
    ("story+math", ["Fred picked up the apple. Fred went to the hallway. Fred dropped the apple. How many letters are in the place where the apple is, times 2?"], ["14"]),
    # arithmetic + text
    ("math+text", ["How many letters are in the word for the result of 3 + 4?"], ["5", "five"]),
    ("math+text", ["What is 12 * 12, and is it even or odd?"], [["144", "even"]]),
    ("math+math", ["What is the sum of the digits of 17 * 23?"], ["13"]),
    ("math+text", ["Count the letter s in mississippi and multiply by 10."], ["40"]),
    # list rules + arithmetic
    ("lists+math", ["[1, 2, 3] -> [2, 4, 6], [5, 10] -> [10, 20]. What is the sum of the result for [7, 8]?"], ["30"]),
    ("lists+text", ["[3, 1, 2] -> [1, 2, 3], [9, 4, 6, 5] -> [4, 5, 6, 9]. What is the largest number in the result for [8, 2, 7]?"], ["8"]),
    # dates + arithmetic
    ("dates+math", ["How many days are there from March 3 2027 to March 17 2027?"], ["14"]),
    ("dates+memory", ["My birthday is July 4.", "What day of the week is my birthday in 2027?"], ["Sunday"]),
    # tools + memory (tool result used in a later step)
    ("tools+math", ["@tool get_weather {\"temperature\": 21}", "What is the temperature plus 10?"], ["31"]),
    # words (embedding neighbours) + text
    ("words+text", ["Give me a synonym for happy, then count its letters."], ["7", "6", "seven", "six"]),
    # logic + memory
    ("logic+memory", ["My name is Ana.", "Ana tells the truth. Ben says Ana lies. Does Ben tell the truth?"], ["no"]),
    # multi-step chains of three
    ("chain3", ["I am 21 years old.", "Double my age, add 8, then tell me if the result is a multiple of 10."], [["50", "yes"]]),
    ("chain3", ["Mary went to the garden. How many vowels are in the place where Mary is, times 3?"], ["6", "six"]),
    ("chain3", ["My name is Alexandra.", "Take the number of letters in my name, square it, and subtract 1."], ["80"]),
]
