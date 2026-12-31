from pathlib import Path
from tempfile import TemporaryDirectory
import unittest, sqlite3, json
from adaptive import session
from events import interact, reason
from recurrence import apply, learn


class FeedbackTests(unittest.TestCase):
    def test_restart_and_replay(self):
        events = json.loads(Path(__file__).with_name("lesson.json").read_text())
        with TemporaryDirectory() as root:
            path = Path(root) / "history.sqlite"
            db = sqlite3.connect(path)
            result = session(db, "accumulate", events)
            self.assertEqual(result[2]["prediction"], (1, 2, 3, 4))
            self.assertEqual(result[-1]["prediction"], (4, 10, 29, 59))
            db.close()
            db = sqlite3.connect(path)
            self.assertEqual(session(db, "accumulate", events[-1:])[0], result[-1])
            self.assertIsNone(session(db, "other", events[-1:])[0]["prediction"])
            with self.assertRaises(ValueError):
                session(
                    db,
                    "accumulate",
                    [{"input": [4], "answer": [4]}, {"input": [1], "answer": [9]}],
                )
            self.assertEqual(session(db, "accumulate", events[-1:])[0], result[-1])
            db.close()

    def test_ambiguous(self):
        db = sqlite3.connect(":memory:")
        with self.assertRaises(ValueError):
            interact(db, "Kai went to the station. Where is Kai?", "office")
        db.close()

    def test_story_learning(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "history.sqlite"
            db = sqlite3.connect(path)
            s = "Kai went to the lab. Kai reported to the library. Where is Kai?"
            self.assertEqual(interact(db, s, "lab")["learned"], {"reported": "stay"})
            db.close()
            db = sqlite3.connect(path)
            with self.assertRaises(ValueError):
                interact(db, s, "library")
            self.assertEqual(
                interact(
                    db,
                    "Mia went to the shop. Mia reported to the office. Where is Mia?",
                )["prediction"],
                "shop",
            )
            db.close()

    def test_inverse(self):
        for clause in ["Eva handed the book to Ari", "Ari received the book from Eva"]:
            self.assertEqual(reason(clause + ". Who gave the book?")[0], "Eva")
            self.assertEqual(reason(clause + ". Who received the book?")[0], "Ari")

    def test_sparse(self):
        rule = learn([((1, 2, 3, 4), (1, 4, 11, 26)), ((4, 2, 9, 1), (4, 10, 29, 59))])
        self.assertEqual(apply(rule, (3, 0, 1)), (3, 6, 13))
