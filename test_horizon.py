import unittest
from horizon import Planner
from payoff import run


class Delayed(unittest.TestCase):
    def test_terminal_and_cycle(self):
        p = Planner(1)
        p.observe(0, 1, 0.15, None)
        p.observe(0, 2, -0.1, 1)
        p.observe(1, 1, 0, 0)
        self.assertEqual(p.choose(0, [1, 2], False), 1)
        p.observe(1, 2, 1, None)
        self.assertEqual(p.choose(0, [1, 2], False), 2)
        self.assertAlmostEqual(p.values[0], 0.84)

    def test_stochastic(self):
        p = Planner(2)
        p.observe("a", 1, 1, None)
        p.observe("a", 1, -1, None)
        self.assertEqual(p.values["a"], 0)

    def test_paths(self):
        for i in range(30):
            self.assertTrue(run(i, 0.94))
            self.assertFalse(run(i, 0))

    def test_pixels(self):
        try:
            import numpy as np
            from arcengine import GameState
        except ImportError:
            self.skipTest("optional arcade toolkit")
        from types import SimpleNamespace
        from pixels import play

        class Dummy:
            def reset(self):
                self.f = np.zeros((64, 64), dtype="uint8")
                self.f[16:24, 16:24] = 3
                return SimpleNamespace(
                    frame=[self.f],
                    state=GameState.NOT_FINISHED,
                    available_actions=[6],
                    levels_completed=0,
                )

            def step(self, action, data):
                hit = self.f[data["y"], data["x"]] == 3
                obs = self.reset()
                if hit:
                    obs.state = GameState.WIN
                    obs.levels_completed = 1
                return obs

        self.assertTrue(play(Dummy(), 111, 5, True)["won"])
