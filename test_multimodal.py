import json, os, tempfile, unittest, base64
from pathlib import Path
from unittest.mock import patch
from combine import plan, respond, media
from teach_td import update, read
from td_ops import execute
import chat


class Composition(unittest.TestCase):
    def test_modalities(self):
        q = "Count letters in the label, then add the spoken digit, then double it"
        self.assertEqual(
            plan(q, {}, [], {"image": ("golf ball", False), "audio": (7, True)})[0], 30
        )

    def test_fail_closed(self):
        for p in [
            "square root",
            "multiply by 1.4",
            "how many digits does it have",
            "square it twice",
            "divide by three",
        ]:
            self.assertIsNone(execute(25, [p])[0])
        self.assertIsNone(execute("hello", ["count the letter e"])[0])
        self.assertEqual(execute(2, ["multiply by five"])[0], 10)

    def test_tool(self):
        msgs = [
            {"role": "tool", "content": '{"scores":[5,8,19]}'},
            {
                "role": "user",
                "content": "Use the scores; select the largest; square it; subtract 1",
            },
        ]
        self.assertEqual(chat.respond(msgs)[0], "360.")

    def test_local_teaching(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.sqlite"
            data = json.loads(
                Path(__file__).with_name("teach-example.json").read_text()
            )
            update(db, data)
            with patch.dict(os.environ, {"PENLOGIC_TD_DB": str(db)}):
                self.assertEqual(
                    chat.respond(
                        [
                            {
                                "role": "user",
                                "content": 'Use "watermelon", then blip, then zorp',
                            }
                        ]
                    )[0],
                    "12.",
                )
                self.assertEqual(execute(8, ["zorp"], read(db))[0], 24)
            with self.assertRaises(ValueError):
                update(db, [dict(data[0], answer=1234)])
            self.assertEqual(execute("banana", ["blip", "zorp"], read(db))[0], 9)

    def test_no_remote(self):
        for url in [
            "file:///etc/hosts",
            "https://example.org/image.png",
            "data:image/png;base64,not-valid",
        ]:
            msg = {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": url}}],
            }
            self.assertTrue(media([msg], "")[1])

    def test_history(self):
        msgs = [
            {"role": "user", "content": "My name is Zora."},
            {
                "role": "user",
                "content": "Use my name; tally its vowels; triple the count; add 4",
            },
        ]
        self.assertEqual(chat.respond(msgs)[0], "10.")
