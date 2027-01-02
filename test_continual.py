from pathlib import Path
import tempfile, unittest, os
import procedures, chat


def turn(t):
    return dict(role="user", content=t)


class Continual(unittest.TestCase):
    def setUp(self):
        self.history = []

    def ask(self, t):
        self.history.append(turn(t))
        return procedures.process(self.history)

    def test_evolving(self):
        self.ask("Teach area: 1 -> 1; 2 -> 4")
        self.assertEqual(self.ask("Apply area: 4"), "10")
        self.ask("Teach area: 3 -> 9")
        self.assertEqual(self.ask("Apply area: 4"), "16")
        self.assertIn("kept", self.ask("Teach area: 4 -> 20; 3 -> 1"))
        self.assertEqual(self.ask("Apply area: 4"), "16")
        self.assertEqual(self.ask("and for 5?"), "25")

    def test_probe(self):
        self.ask("Teach cost: 1 -> 1; 2 -> 4")
        self.assertIn("return for -1?", self.ask("/probe cost"))
        self.ask("Teach cost: -1 -> 1")
        self.assertEqual(self.ask("Apply cost: 6"), "36")
        self.assertIn("no distinguishing", self.ask("/probe absent"))

    def test_roles(self):
        self.history = [
            dict(role=r, content="Teach wrong: dog -> DOG; cow -> COW")
            for r in ("assistant", "system", "tool")
        ]
        self.assertIn("haven't", self.ask("Apply wrong: cat"))
        self.assertIsNone(self.ask("hi"))
        self.assertIsNone(self.ask("What about cat?"))

    def test_composition(self):
        self.ask("Teach initials: low tide -> LT; the old barn -> TOB")
        self.ask("Teach ticket: x -> Z-x; apple -> Z-apple")
        self.assertEqual(self.ask("Apply initials | ticket: happy new year"), "Z-HNY")

    def test_chain_snapshot(self):
        self.ask("Teach scale: 1 -> 1; 2 -> 4")
        self.ask("Teach square: 1 -> 1; 2 -> 4; 3 -> 9")
        self.assertIn(
            "scale → square", self.ask("Teach both: 1 -> 1; 2 -> 16; 3 -> 49; 5 -> 169")
        )
        self.assertEqual(self.ask("Apply both: 7"), "361")
        self.ask("Teach scale: 3 -> 9")
        self.assertEqual(self.ask("Apply scale: 7"), "49")
        self.assertEqual(self.ask("Apply both: 7"), "361")

    def test_stream(self):
        for a, b, y in [(2, 3, 17), (3, 5, 25), (2, 8, 32), (6, 4, 28)]:
            self.ask(f"Teach fee: ship {a} boxes {b} miles -> ${y}")
        self.assertEqual(self.ask("Ship 5 boxes 20 miles?"), "$74")
        self.assertIsNone(self.ask("Ship 5 miles 20 boxes?"))
        self.assertIsNone(self.ask("Ship 5 boxes 20 meters"))
        self.assertIn("kept", self.ask("Teach fee: ship 2 boxes 3 miles -> $19"))
        self.assertEqual(self.ask("Ship 5 boxes 20 miles?"), "$74")
        self.ask(
            "Teach flat: ship 2 boxes 3 miles -> $6; ship 3 boxes 5 miles -> $9; ship 2 boxes 8 miles -> $6"
        )
        self.assertIn("Multiple", self.ask("ship 5 boxes 20 miles"))

    def test_history(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test"
            for s in [
                "Teach mark: abc -> ABC; def -> DEF",
                "Teach mark: abc -> aaa",
                "private text",
            ]:
                procedures.save(p, s, self.ask(s))
            self.history = procedures.load(p)
            self.assertEqual(len(self.history), 1)
            self.assertEqual(self.ask("Apply mark: hello"), "HELLO")

    def test_chat(self):
        h = [
            turn(
                "Teach rows: 2 rows of 3 -> 6; 3 rows of 5 -> 15; 7 rows of 2 -> 14; 4 rows of 5 -> 20"
            ),
            turn("6 rows of 7"),
        ]
        self.assertEqual(
            chat.completion({"messages": h})["choices"][0]["message"]["content"], "42"
        )

    @unittest.skipUnless(
        os.getenv("PENLOGIC_FOLD")
        and Path(os.getenv("PENLOGIC_FOLD", "")).with_suffix(".senses").exists(),
        "local v2 bundle",
    )
    def test_context(self):
        import sense_memory

        self.assertIn(
            "water",
            sense_memory.handle(
                [turn("The river overflowed."), turn("What does bank mean here?")]
            ),
        )
        self.assertIn(
            "financial",
            sense_memory.handle([turn("What does bank mean in loans savings money?")]),
        )
