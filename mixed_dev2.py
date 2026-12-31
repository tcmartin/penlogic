"""Held-out questions that need two or more PenLogic skills combined.

Written blind to the implementation (only the skill list was known), with wording that
differs from mixed_cases.py. Each case is a list of user turns; the final reply passes if it
contains one of the expected strings (case-insensitive). A nested list means every part must
appear. Every expected answer was recomputed by a script before saving.
"""

CASES = [
    # memory + text
    ("memory+text", ["Hi, I'm Bartholomew.", "How many vowels does my name have?"], ["4", "four"]),
    ("memory+text", ["I'm from Albuquerque.", "Could you reverse the name of the place I'm from?"], ["euqreuqubla"]),
    ("memory+text", ["I work as a carpenter.", "How many r's are in my job?"], ["2", "two"]),
    # memory + math / numbers / dates
    ("memory+math", ["I'm 58 years old.", "In how many years will I turn 100?"], ["42"]),
    ("memory+math", ["I am 17 years old.", "If you split my age in half, what do you get?"], ["8.5"]),
    ("memory+numbers", ["I am 45 years old.", "Is my age a multiple of 9?"], ["yes"]),
    ("memory+dates", ["My birthday is on November 23.", "Which day of the week does my birthday fall on in 2028?"], ["Thursday"]),
    ("memory+dates", ["My birthday is February 14.", "How many days are there from January 1 2027 until my birthday in 2027?"], ["44"]),
    # story + text / math / memory
    ("story+text", ["Sandra journeyed to the bathroom. Daniel moved to the bedroom. Sandra went back to the kitchen.", "Spell the room Sandra is in backwards."], ["nehctik"]),
    ("story+text", ["Mary grabbed the football. Mary travelled to the garden. Mary handed the football to John.", "Who has the football? Write their name in capitals."], ["JOHN"]),
    ("story+math", ["Daniel picked up the apple. Daniel picked up the milk. Daniel dropped the apple. Sandra got the football.", "How many objects is Daniel carrying, multiplied by 6?"], ["6", "six"]),
    ("story+math", ["Bill went to the office. Fred journeyed to the office. Jeff moved to the garden.", "How many people are in the office? Add 15 to that."], ["17"]),
    ("story+memory", ["My name is Julie.", "Julie went to the cinema. Julie picked up the umbrella. Julie went to the park.", "Where am I?"], ["park"]),
    # arithmetic + number facts / text
    ("math+numbers", ["Work out 9 * 7 + 2 and write the answer as a word."], ["sixty-five", "sixty five"]),
    ("text+math", ["Reverse the word 'stressed', then tell me how many letters it has times 4."], ["32"]),
    ("text+math", ["How many vowels are in 'encyclopedia'? Multiply that by (3 + 2)."], ["25"]),
    ("math+numbers", ["What's (48 - 13) * 2, and is that number even?"], [["70", "even"]]),
    # list rules + math / numbers
    ("lists+math", ["[2, 5] -> [5, 2], [7, 1, 4] -> [4, 1, 7]. What would [3, 9, 6] become, and what's its first number times 10?"], ["60"]),
    ("lists+math", ["Learn this rule: [4] -> [5], [10, 20] -> [11, 21]. Apply it to [6, 0, 99] and give me the maximum."], ["100"]),
    ("lists+numbers", ["[1, 2, 3] -> [3, 6, 9], [5] -> [15]. Take [4, 7], apply the rule, and tell me whether the sum is odd or even."], [["33", "odd"]]),
    # dates + math / numbers
    ("dates+math", ["How many days are there from 1 June 2027 to 1 September 2027? Divide that by 2."], ["46"]),
    ("dates+numbers", ["Count the days from January 10 2027 to February 20 2027. Is that number a multiple of 7?"], [["41", "no"]]),
    # tool results + math / text / numbers
    ("tools+math", ["@tool get_stock {\"symbol\": \"ACME\", \"price\": 125, \"change\": -7}", "Add 30 to the price and then halve it."], ["77.5"]),
    ("tools+text", ["@tool lookup_user {\"username\": \"marigold\", \"followers\": 812}", "Spell the username backwards."], ["dlogiram"]),
    ("tools+numbers", ["@tool get_weather {\"city\": \"Oslo\", \"temperature\": -4, \"humidity\": 81}", "Tell me whether the humidity is odd or even, and the sum of its digits."], [["odd", "9"]]),
    # synonyms + memory
    ("words+memory", ["My favourite word is quick.", "Give me a synonym of my favourite word."], ["fast", "rapid", "speedy", "swift", "hasty", "brisk", "prompt", "nimble"]),
    # truth-teller logic + memory / text
    ("logic+memory", ["My name is Ravi.", "Ravi lies. Tom says Ravi tells the truth. Uma says Tom lies. Is Uma telling the truth?"], ["yes"]),
    ("logic+text", ["Kim tells the truth. Lee says Kim is a liar. Write the name of whoever is lying, in reverse."], ["eel"]),
    # chains of three skills
    ("chain3", ["I live in Denver.", "@tool get_distance {\"from\": \"Denver\", \"to\": \"Boise\", \"miles\": 830}", "How far is it from my city to Boise in miles, times 2?"], ["1660", "1,660"]),
    ("chain3", ["I'm 32 years old.", "Take my age, subtract 5, and spell the result as a word."], ["twenty-seven", "twenty seven"]),
    ("chain3", ["My name is Genevieve.", "Count the e's in my name, multiply by 11, and tell me the digit sum."], ["8", "eight"]),
    ("chain3", ["Sandra travelled to the garden. Sandra picked up the football. Sandra journeyed to the bedroom.", "How many vowels does the room with the football have, plus 4?"], ["7", "seven"]),
    ("chain3", ["I live in Philadelphia.", "Count the letters in my city, double it, and tell me whether that's a multiple of 4."], [["24", "yes"]]),
    ("chain3", ["@tool get_order {\"order_id\": 5521, \"items\": 3, \"unit_price\": 14}", "What's the total cost (items times unit price)? Say it as a word."], ["forty-two", "forty two"]),
    ("chain3", ["[3, 4] -> [9, 16], [5] -> [25]. Apply that to [2, 6], add the results together, and tell me if the total is even."], [["40", "even"]]),
    ("chain3", ["My birthday is August 9.", "What weekday is my birthday in 2029, and how many letters does that weekday have?"], [["Thursday", "8"]]),
    ("chain3", ["Mary picked up the milk. Mary gave the milk to Fred. Fred went to the office.", "Who has the milk? Count the letters in that name and multiply by 9."], ["36"]),
    ("chain3", ["Anna says Bea lies. Bea tells the truth. How many letters are in the liar's name, squared?"], ["16", "sixteen"]),
    ("chain3", ["I am 26 years old.", "My favorite number is 14.", "Multiply my age by my favourite number and add up the digits of the result."], ["13", "thirteen"]),
    ("chain3", ["How many days are there from 15 March 2027 to 4 April 2027? Write that number out in words, then count its letters."], ["6", "six"]),
]
