import json, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from exact_memory import teach, read, ask, Basis
from chat import respond


class Exact(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name) / "knowledge.sqlite"
        self.cases = json.loads(
            Path(__file__).with_name("exact-example.json").read_text()
        )
        teach(self.p, self.cases)

    def test_ambiguous(self):
        b = Basis()
        b.learn({"a": 2, "b": 1}, 11)
        self.assertIsNone(b.predict({"a": 1}))
        self.assertEqual(b.predict({"a": 4, "b": 2}), 22)
        b.learn({"b": 1, "a": 1}, 8)
        self.assertEqual(b.predict({"a": 1}), 3)
        self.assertEqual(b.predict({"a": 4, "b": 2}), 22)

    def test_active(self):
        pool = [
            dict(name="cafe", input=x)
            for x in [
                "1 tea",
                "2 toast",
                "3 toast + 1 tea",
                "1 bread",
                "2 bread + 2 toast",
            ]
        ]
        self.assertEqual(ask(self.p, pool), [1, 3])
        self.assertEqual(read(self.p, pool), [3, None, None, None, None])
        teach(self.p, [dict(pool[i], answer=y) for i, y in [(1, 7), (3, 8)]])
        self.assertEqual(read(self.p, pool), [3, 7, "27/2", 8, 23])
        self.assertEqual(ask(self.p, pool), [])

    def test_rollback(self):
        novel = {"name": "cafe", "input": "2 plum", "answer": 4}
        with self.assertRaises(ValueError):
            teach(self.p, [novel, dict(self.cases[0], answer=12)])
        self.assertEqual(read(self.p, [novel, self.cases[0]]), [None, 11])
        self.assertEqual(teach(self.p, self.cases)["new_constraints"], 0)

    def test_chat(self):
        with patch.dict(os.environ, {"PENLOGIC_EXACT_DB": str(self.p)}):

            def send(x):
                return respond([dict(role="user", content=x)])[0]

            self.assertEqual(
                send('/infer {"name":"cafe","input":"4 tea + 3 cake"}'), "27"
            )
            self.assertIn("More examples", send('/infer {"input":"1 pear"}'))
            self.assertIn("[0]", send('/ask [{"input":"1 pear"}]'))

    def test_shift(self):
        self.assertEqual(
            read(
                self.p, [dict(kind="stencil", name="signals", input=[[1, 0], [0, 1]])]
            ),
            [[[0, 2], [2, 0]]],
        )

    def test_bad_payload(self):
        for x in [
            None,
            [],
            [{}],
            [dict(input={"ab": True}, answer=0)],
            [dict(input="2 x", answer=1.5)],
        ]:
            with self.assertRaises(ValueError):
                teach(self.p, x)
