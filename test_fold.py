import json, struct, tempfile, unittest
from pathlib import Path
from tensor_shelf import Shelf, signature
from folded_space import Folded, HEADER
from push_control import command, ROOT


class Recovery(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "data"

    def test_words(self):
        lex = b"cat\npet\nrain"
        data = (
            HEADER.pack(b"PL01", 3, 1, len(lex))
            + lex
            + struct.pack("<3f", 0, 1, 0)
            + bytes([255, 254, 0])
        )
        self.path.write_bytes(data)
        model = Folded(self.path)
        self.assertEqual(model.choose("cat", ["rain", "pet"]), "pet")
        self.assertEqual(model.broader("pet", "cat"), "pet")
        self.assertIsNone(model.choose("absent", ["pet", "rain"]))
        model.data.close()
        self.path.write_bytes(data[:-1])
        with self.assertRaises(ValueError):
            Folded(self.path)

    def test_shelf(self):
        self.path.write_bytes(b"012345678")
        meta = self.path.with_suffix(".json")
        meta.write_text(
            json.dumps(
                dict(
                    file=str(self.path),
                    identity=signature(self.path.stat()),
                    tensors={"x": [1, 2, 4, [2, 4], 0]},
                )
            )
        )
        with Shelf(meta) as shelf:
            self.assertEqual(shelf.read("x", 1, 2), b"3456")
            for args in [(-1, 1), (3, 2), (0, 0)]:
                with self.assertRaises(IndexError):
                    shelf.read("x", *args)
            self.path.write_bytes(b"new")
            with self.assertRaises(ValueError):
                shelf.read("x", 0)
        with self.assertRaises(ValueError):
            Shelf(meta)

    def test_request(self):
        for change in [
            dict(state=[False] * 5),
            dict(plan=[2] * 10),
            dict(goal=[0, 0, float("nan")]),
            dict(prior="missing"),
            dict(seed=-1),
        ]:
            task = dict(state=[0] * 5, goal=[0] * 3)
            task.update(change)
            self.assertTrue(
                command([], "/pushsim " + json.dumps(task)).startswith("Use /pushsim")
            )
        self.assertTrue(
            json.loads(command([], '/pushsim {"state":[0,0,0,0,0],"goal":[0,0,0]}'))[
                "reached"
            ]
        )

    @unittest.skipUnless((ROOT / "push-v1.so").exists(), "compile push_plan.cpp first")
    def test_actions(self):
        out = json.loads(command([], '/pushsim {"state":[0,0,0.3,0,1],"seed":7}'))
        self.assertEqual(out["next_seed"], 8)
        self.assertEqual(len(out["next_plan"]), 10)
        self.assertTrue(all(abs(x) <= 1 for x in out["action"] + out["next_plan"]))
