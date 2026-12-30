import unittest
from solve import answer, expression, ast


class PolicyTests(unittest.TestCase):
    def test_stack(self):
        self.assertEqual(
            answer("Complete so parentheses are closed. Input: { [ ] < ("), ") > }"
        )

    def test_math(self):
        self.assertEqual(answer("((-4 - -3) * 8) ="), "-8")
        with self.assertRaises(ValueError):
            expression(ast.parse("print(1)", mode="eval").body)

    def test_movement(self):
        self.assertEqual(
            answer(
                "Do you return to the starting point? Take 3 steps. Turn around. Take 3 steps."
            ),
            "Yes",
        )

    def test_reordered_options(self):
        self.assertEqual(
            answer(
                "Which sentence has the correct adjective order:\nOptions:\n(A) blue huge car\n(B) huge blue car"
            ),
            "(B)",
        )

    def test_unknown(self):
        self.assertEqual(answer("Who won the race?\nOptions:\n(A) Jo\n(B) Li"), "")

    def test_swaps(self):
        q = "Alice, Bob, and Claire play: Alice has red, Bob has green, and Claire has blue.\nFirst, Alice and Claire swap balls. Finally, Claire and Bob swap balls. At the end, Bob has\nOptions:\n(A) green\n(B) blue\n(C) red"
        self.assertEqual(answer(q), "(C)")
