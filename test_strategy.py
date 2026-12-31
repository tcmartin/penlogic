import unittest, sys
from unittest.mock import patch, Mock
from chat import respond
from combine import plan
from strategy import search, stacks, lake, solve


def ask(text):
    return respond([dict(role="user", content=text)])[0]


class Strategy(unittest.TestCase):
    def test_code(self):
        s = ask('/python [["Ab","BA"],["Cd","DC"],["xy","YX"]]')
        ns = {}
        exec(s, ns)
        self.assertEqual(ns["transform"]("mouse"), "ESUOM")
        self.assertTrue(ask('/python ["bad"]').startswith("Invalid"))
        self.assertIsNone(solve([("abc", "def")]))

    def test_shelves(self):
        self.assertEqual(ask('/shelves [["AB","",""],["A","B",""]]'), "1 → 2")
        self.assertTrue(ask("/shelves [[],[]]").startswith("Invalid"))

    def test_lake(self):
        self.assertEqual(search(lake(["SH", "FG"]))[0], (1, 2))
        self.assertIsNone(search(lake(["SH", "HG"]))[0])

    def test_photo(self):
        self.assertEqual(
            plan("What is in the photo?", {}, [], {"image": ("church", True)}),
            ("church", []),
        )

    def test_two_turns(self):
        history = [
            dict(role="user", content=[{"type": "image_url"}]),
            dict(role="user", content=[{"type": "input_audio"}]),
            dict(
                role="user",
                content="Count letters in the label, then add the spoken digit",
            ),
        ]
        with patch.dict(
            sys.modules,
            {
                "senses": Mock(
                    read_part=lambda p: (
                        "church" if p["type"] == "image_url" else 4,
                        True,
                    )
                )
            },
        ):
            self.assertIn("I get 10.", respond(history)[0])

    @unittest.skipIf(sys.flags.no_site, "optional game rules")
    def test_boards(self):
        self.assertIn("#", ask("/chess 7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"))
        self.assertEqual(ask("/go19"), "Q4")
        self.assertIn("Q4", ask("/risk19"))
        self.assertIn("Invalid", ask("/risk19 A0"))
        self.assertIn("Invalid", ask("/go19 Q4 Q4"))
        self.assertEqual(ask("/go19 pass pass"), "Game over")
        self.assertRegex(ask("/go C3 D3"), r"^[A-E][1-5]$")
        self.assertIn("Invalid", ask("/go C3 C3"))
