import json, os, sqlite3, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import chat
from library_index import build
from passage_store import teach
from reference import answer
from reader import sentences


def user(text):
    return dict(role="user", content=text)


class Reading(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.notes = root / "notes.sqlite"
        self.env = patch.dict(
            os.environ,
            {
                "PENLOGIC_INDEX": str(root / "library.sqlite"),
                "PENLOGIC_WIKI": str(root),
                "PENLOGIC_PRIMARY": str(root / "absent"),
                "PENLOGIC_TITLES": str(root / "absent"),
                "PENLOGIC_NOTES": str(self.notes),
                "PENLOGIC_SCIENCE": str(root / "absent"),
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        (root / "shard0.txt").write_text(
            " = Vera Milo = \n\nVera Milo (20 March 1875 – 18 June 1930) was a botanist who worked in Naples.\n\n = Aldora = \n\nAldora is an island. Its capital is Heron Bay.\n\n"
        )
        build(root, root / "library.sqlite")

    def ask(self, *turns):
        history = []
        for text in turns:
            history.append(user(text))
            reply = chat.completion({"messages": history})["choices"][0]["message"]
            history.append(reply)
        return reply["content"]

    def test_reference(self):
        self.assertIn("botanist", self.ask("Who was Vera Milo?"))
        self.assertIn(
            "20 March 1875", self.ask("Who was Vera Milo?", "When was she born?")
        )
        self.assertIn("Heron Bay", self.ask("What is the capital of Aldora?"))

    def test_calendar(self):
        self.assertIn("died at 55", self.ask("How old was Vera Milo when she died?"))
        self.assertIn(
            "died at 55", self.ask("Who was Vera Milo?", "How old was she at death?")
        )

    def test_new_knowledge(self):
        teach(
            self.notes,
            [
                (
                    "Handbook",
                    "The Zephyr office opens at noon. Evening pickup ends at five.",
                )
            ],
        )
        self.assertIn("noon", self.ask("When does the Zephyr office open?"))
        with self.assertRaises(ValueError):
            teach(self.notes, [("Other", "New data"), ("Handbook", "Changed data")])
        self.assertIn("noon", self.ask("When does the Zephyr office open?"))
        self.assertEqual(teach(self.notes, [("Other", "New data")]), 1)

    def test_unsupported(self):
        self.assertNotIn("Wikipedia", self.ask("What is the capital of Zyrpitania?"))
        self.assertNotIn("Wikipedia", self.ask("Who currently runs Aldora?"))
        self.assertNotIn("Wikipedia", self.ask("Why did Vera Milo build a submarine?"))

    def test_sources(self):
        note = "Passage: Orin painted the ceiling. Jax repaired the roof. The roof was red."
        self.assertIn("Orin", self.ask(note, "Who painted the ceiling?"))
        self.assertIn("Jax", self.ask(note + " Question: Who repaired the roof?"))
        self.assertIn("can't", self.ask(note + " Question: Who owned the land?"))
        self.assertEqual(
            len(sentences(self.ask("Summarize in one sentence: " + note))), 1
        )

    def test_creative(self):
        poem = self.ask("Write me a short poem about the sea.")
        self.assertGreaterEqual(len(poem.splitlines()), 4)
        self.assertIn("sea", poem.lower())
        self.assertNotEqual(poem, self.ask("Write a poem about rain."))

    def test_tools(self):
        t = [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "Weather at a place",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ]
        self.assertEqual(
            chat.respond([user("Who was Vera Milo?")], t),
            chat._structured([user("Who was Vera Milo?")], t),
        )


class ToolHistory(unittest.TestCase):
    def test_history(self):
        turns = [
            dict(
                role="tool",
                name="meter",
                content=json.dumps({"data": {"energyKwh": v}}),
            )
            for v in [25, 30, 45]
        ]
        turns[1:1] = [user("hello"), dict(role="assistant", content="hi")] * 20
        for q, expected in [
            ("What is the average energy kwh across the results?", "33.333"),
            (
                "How much did energy kwh change from the first to the last reading?",
                "20",
            ),
            ("What was the energy kwh in the second result?", "30"),
        ]:
            self.assertIn(expected, chat.respond(turns + [user(q)])[0])

    def test_tool_overlap(self):
        from history_qa import recall_tool

        turns = [dict(role="tool", content='{"left":{"cost":9},"right":{"cost":18}}')]
        self.assertIsNone(
            recall_tool(
                turns + [user("Which cost?")], "What is the cost in the result?"
            )
        )
