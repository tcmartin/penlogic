import json, unittest
from weight_space import ROOT, selector, predict_labels, choose, prompt


class Small:
    kernel = [1]

    def pooled(self, terms, j):
        return {
            "aqua": [1, 0],
            "pond": [0.9, 0.1],
            "flame": [0, 1],
            "fire": [0.1, 0.9],
        }.get(terms[0], [0, 0])


class Learning(unittest.TestCase):
    def test_invent_labels(self):
        pairs = [("aqua", "m"), ("flame", "n")]
        self.assertEqual(predict_labels(Small(), pairs, "pond"), "m")
        self.assertEqual(predict_labels(Small(), pairs, "fire"), "n")
        self.assertIsNone(predict_labels(Small(), pairs, "zip"))
        self.assertEqual(predict_labels(Small(), pairs + [("pond", "n")], "pond"), "n")
        with self.assertRaises(ValueError):
            predict_labels(Small(), pairs + [("aqua", "n")], "pond")

    def test_parsing(self):
        self.assertIsNone(choose("Who? A. one C. three"))
        self.assertIsNone(choose("What? A. one"))
        self.assertIn("JSON", prompt("/classify {}"))

    @unittest.skipUnless((ROOT / "fit.json").exists(), "Local metric tables required")
    def test_live(self):
        import chat

        def ask(text):
            return chat.respond([dict(role="user", content=text)])[0]

        turns = []

        def talk(text):
            turns.append(dict(role="user", content=text))
            return chat.respond(turns)[0]

        self.assertIn(
            "4 examples",
            talk("Learn labels: piano -> L; trumpet -> L; red -> Q; blue -> Q"),
        )
        self.assertEqual(talk("Classify: green"), "Q")
        self.assertIn("conflicting", talk("Add labels: piano -> Q"))
        self.assertIn("6 examples", talk("Add labels: horse -> V; dog -> V"))
        self.assertEqual(talk("Classify: piano"), "L")
        q = "What instrument has strings? A) violin B) rain C) ocean D) red"
        self.assertIn("best guess", ask(q))
        task = {
            "examples": [["red", "Q"], ["blue", "Q"], ["trumpet", "L"], ["piano", "L"]],
            "query": "green",
        }
        self.assertEqual(ask("/classify " + json.dumps(task)), "Q")
