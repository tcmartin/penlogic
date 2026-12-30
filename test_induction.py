import unittest
from induction import induce, run, lift, library, expand
from list_eval import TRAIN, TEST


class Discovery(unittest.TestCase):
    def test_unseen_tasks(self):
        self.assertFalse(set(TRAIN) & set(TEST))
        self.assertEqual(len(set(TRAIN + TEST)), 250)

    def test_unification(self):
        (rule,) = library([("x[:1]", "x[2:]"), ("x[:3]", "x[4:]")])
        self.assertEqual(expand(rule, 5), ("x[:5]", "x[6:]"))

    def test_learn_delete(self):
        # Demonstrate removal at fixed offsets, then infer removal at the maximum.
        xs = [
            (3, 2, 1, 4),
            (7, 9, 4, 2, 1),
            (5, 2, 9, 7),
            (9, 5, 3, 2, 4, 1),
            (1, 0, 3, 6, 4),
            (5, 1, 2, 4, 8, 6),
        ]
        programs = []
        for i in (1, 2):
            p, _ = induce([(x, x[:i] + x[i + 1 :]) for x in xs], 2)
            self.assertIsNotNone(p)
            programs.append(p)
        operators = lift(programs)
        demos = [(x, tuple(v for v in x if v != max(x))) for x in xs]
        # A duplicate maximum distinguishes deleting one position from filtering.
        demos.append(((3, 8, 5, 8, 2), (3, 5, 8, 2)))
        self.assertIsNone(induce(demos, 1)[0])
        p, _ = induce(demos, 1, operators)
        self.assertEqual(run(p, (9, 1, 4, 9, 3, 2)), (1, 4, 9, 3, 2))

    def test_unseen_size(self):
        demos = [((1, 2), (4, 7)), ((2, 3, 4), (7, 10, 13)), ((4,), (13,))]
        p, _ = induce(demos, 1)
        self.assertEqual(run(p, tuple(range(20))), tuple(3 * v + 1 for v in range(20)))


class DemoCLI(unittest.TestCase):
    def test_bundled(self):
        from discover import discover
        import json
        from pathlib import Path

        data = json.loads(Path(__file__).with_name("example.json").read_text())
        for mode in ["reuse", "fragments"]:
            self.assertEqual(
                discover(data, mode=mode)["predictions"][0], (1, 4, 9, 3, 2)
            )
        self.assertIsNone(discover(data, mode="scratch")["python"])

    def test_reject_non_numbers(self):
        from discover import numbers

        with self.assertRaises(ValueError):
            numbers(["not an integer"])
