from unittest import TestCase, skipUnless
from unittest.mock import patch
import chat
from category_transfer import rules, handle, ROOT


def turn(text):
    return dict(role="user", content=text)


class Links(TestCase):
    def test_explicit(self):
        with patch("category_transfer.categories", side_effect=AssertionError):
            self.assertEqual(
                rules("zoo -> port; port -> gate 22", "Where does the zoo go?"),
                "gate 22. zoo → port → gate 22",
            )
            self.assertIn("conflicting", rules("zoo -> lake; zoo -> town", "Route zoo"))
            self.assertIn("back to", rules("town -> city; city -> town", "Route town"))

    def test_context(self):
        note = turn("Rules: zoo -> port; port -> gate 22")
        self.assertIn("gate 22", handle([note, turn("Route zoo.")]))
        self.assertIsNone(handle([note, turn("hello"), turn("Route zoo.")]))

    def test_missing(self):
        with patch("category_transfer.categories", side_effect=FileNotFoundError):
            self.assertIn(
                "unavailable", handle([turn("Which is broader, a cat or an animal?")])
            )

    @skipUnless((ROOT / "wide/metric.json").exists(), "local weights required")
    def test_live(self):
        def ask(q):
            return chat.completion({"messages": [turn(q)]})["choices"][0]["message"][
                "content"
            ]

        self.assertIn("animal is broader", ask("Which is broader, a dog or an animal?"))
        self.assertIn(
            "vehicle",
            ask("Which category best fits a truck: vehicle, fish, or instrument?"),
        )
        self.assertIn(
            "eagle → bird → amber → river",
            ask(
                "Rules: bird -> amber; fish -> cobalt; amber -> river; cobalt -> lake. Question: Route an eagle."
            ),
        )
        self.assertIn(
            "a yellow pass",
            ask(
                "Rules: Every bird is a flyer. Every fish is a swimmer. Every flyer gets a yellow pass. Question: What does an eagle get?"
            ),
        )
        self.assertIn(
            "can't infer",
            ask("Rules: bird -> amber; fish -> cobalt. Question: Route a qxyzzword."),
        )
