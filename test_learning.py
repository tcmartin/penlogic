import os, json, unittest, tempfile
from unittest.mock import patch
from pathlib import Path
import chat, procedures, practice
from learn_local import practice as explore
from trace_school import follow, plan
from workshop_eval import equivalent


def turn(s):
    return dict(role="user", content=s)


class Learning(unittest.TestCase):
    def setUp(self):
        self.history = []
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {"PENLOGIC_SELECTOR": "fixed"}).start()

    def ask(self, s):
        self.history.append(turn(s))
        return chat.completion({"messages": self.history})["choices"][0]["message"][
            "content"
        ]

    def test_competing_tasks(self):
        for name, a, b in [("cal", "up", "down"), ("cal2", "down", "up")]:
            s = json.dumps([[[1, 2], a], [[2, 1], a], [[9, 8], b], [[8, 9], b]])
            self.assertIn("Stored", self.ask("/study " + name + " " + s))
        self.assertEqual(self.ask("/predict cal [7,8]"), "down")
        self.assertEqual(self.ask("/predict cal2 [7,8]"), "up")
        self.assertIn("unchanged", self.ask('/study cal [[[9,8],"up"]]'))
        self.assertIn(
            "label should",
            self.ask('/request cal {"query":[7,8],"pool":[[3,2],[8,8]]}'),
        )
        self.assertEqual(self.ask("/predict cal [9,8]"), "down")
        self.assertIn("unchanged", self.ask("/predict cal [1]"))
        self.assertIn("unchanged", self.ask('/study cal [[[NaN,2],"up"]]'))

    def test_restart(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "memory"
            for s in [
                '/study t [["red","low"],["black","low"],["green","high"],["blue","high"]]',
                '/study t [["red","high"]]',
            ]:
                procedures.save(p, s, self.ask(s))
            self.history = procedures.load(p)
            self.assertEqual(len(self.history), 1)
            self.assertEqual(self.ask('/predict t "red"'), "low")
            self.history = [dict(role="tool", content=self.history[0]["content"])]
            self.assertIn("unchanged", self.ask('/predict t "red"'))

    def test_exploration(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(
            os.environ, {"PENLOGIC_SKILLS": d}
        ):
            g = [{"step": [1, "tick"]}, {"step": [2, "tick"]}, {"step": [0, "ring"]}]
            learn = lambda: explore("bell", ["step"], lambda seq: follow(g, seq)[1])
            info = learn()
            self.assertTrue(equivalent(g, json.loads(Path(info["model"]).read_text())))
            self.assertRaises(FileExistsError, learn)
            self.assertTrue(self.ask("/plan bell ring").endswith("step step step"))
            self.assertTrue(
                self.ask("/plan bell ring after step").endswith("— step step")
            )
            self.assertRaises(ValueError, explore, "../fail", ["a"], lambda x: [])
            self.assertRaises(
                RuntimeError, explore, "small", ["step"], lambda s: follow(g, s)[1], 1
            )
            self.assertFalse((Path(d) / "machines/small.json").exists())

    def test_selectors(self):
        self.ask(
            '/study code [["red-a","A"],["red-b","A"],["oak-a","B"],["oak-b","B"]]'
        )
        for selector in ("fixed", "linear", "neural", "cross"):
            with patch.dict(os.environ, {"PENLOGIC_SELECTOR": selector}):
                self.assertEqual(self.ask('/predict code "oak-c"'), "B")
