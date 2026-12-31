"""A small, author-written challenge set. No variations or repeated numeric substitutions."""

from unittest.mock import patch
import chat

QUESTIONS = [
    (
        "My name is Mira.",
        "How many vowels are in my name? Double that and add three.",
        "7",
    ),
    (
        "My name is Tobias.",
        "Use my name, then count its letters, then add the number of vowels in it.",
        "9",
    ),
    (
        "I live in Oslo.",
        "If you reverse my city and uppercase the result, what do you get?",
        "OLSO",
    ),
    (
        "I live in Austin.",
        "Take my city; count the consonants; give me twice that many.",
        "6",
    ),
    (
        "My favorite color is orange.",
        "Which is bigger, the number of vowels or consonants in my favorite color?",
        "equal",
    ),
    (
        "Pia went to the attic.",
        "Where is Pia? Then count vowels, then multiply by 5.",
        "10",
    ),
    (
        "Kai moved to the garden.",
        "Spell Kai's current location backwards in capitals.",
        "NEDRAG",
    ),
    (
        "Lee moved to the office.",
        "Take the word for the room Lee is in. How many letters does it have?",
        "6",
    ),
    (
        "",
        "Starting from 18, triple it and subtract 8. Give me only the final answer.",
        "46",
    ),
    (
        "",
        "Start with 18; triple it; decrease that by 8; write it in words.",
        "forty-six",
    ),
    ("", "Take 27, then divide by three, then spell the result.", "nine"),
    ("", "Take 14. Square it, then subtract the original number.", "182"),
    ("", "Begin with 31; add seven; multiply the total by 3; sum the digits.", "6"),
    ("", "Use [1, 12, 3]; reverse the order; select the first entry; triple it.", "9"),
    ("", "What is the difference between the highest and lowest in [9, 6, 20]?", "14"),
    ("", "From [11, 22, 3], take the middle number and sum its digits.", "4"),
    ("", "Find the biggest number in [2, 18, 5] and double it.", "36"),
    ("", 'Use "typewriter"; count the consonants; square the result.', "49"),
    (
        "",
        'Start with "Seattle"; how many vowels are there; add two; spell that out.',
        "five",
    ),
    ("", "Reverse 'peach' and give me only its second letter.", "c"),
    ("", "How many distinct letters does 'banana' contain?", "3"),
    (
        "",
        'Use "abc"; reverse the text; change to uppercase; append an exclamation mark.',
        "CBA!",
    ),
    ("", "Take 13; multiply by 6; count the digits in the answer.", "2"),
    ("", "Take 2, then double it twice, then add one.", "9"),
]


def audit():
    for mode in ["original", "chat"]:
        outcomes = {"correct": 0, "refusal": 0, "other": 0}
        for i, (history, text, y) in enumerate(QUESTIONS):
            msgs = [{"role": "user", "content": m} for m in [history, text] if m]
            if mode == "original":
                with patch("combine.respond", return_value=None):
                    result = chat.respond(msgs)[0]
            else:
                result = chat.respond(msgs)[0]
            result = result.strip().rstrip(".")
            status = (
                "correct"
                if result == y
                else "refusal" if result.startswith(("I can't", "I don't")) else "other"
            )
            outcomes[status] += 1
            if status == "other":
                print(mode, i, repr(result), "expected", repr(y))
        print(mode, outcomes)


if __name__ == "__main__":
    audit()
