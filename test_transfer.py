import random, unittest
from compose_grid import solve_task, grid, view


class Invented(unittest.TestCase):
    def test_stamp(self):
        def pair(n, i, j):
            g = [[0] * n for _ in range(n)]
            g[i][j] = 2
            target = [r[:] for r in g]
            target[i - 1][j] = 8
            target[i][j + 1] = 3
            return g, target

        pairs = [pair(7, 2, 2), pair(6, 1, 3), pair(8, 4, 4)]
        q, t = pair(9, 5, 2)
        self.assertEqual(solve_task(pairs, [q])[0][0], grid(t))

    def test_strip_rotate(self):
        rng = random.Random(100)

        def pair(n):
            g = tuple(tuple(rng.randrange(1, 8) for _ in range(n)) for _ in range(4))
            return g[:2] + ((0,) * n,) + g[2:], view(g, 5)

        pairs = [pair(n) for n in (5, 7, 8)]
        q, t = pair(6)
        self.assertEqual(solve_task(pairs, [q])[0][0], t)

    def test_periodic(self):
        def pair(n):
            z = tuple(tuple(1 + (x + 2 * y) % 3 for x in range(n)) for y in range(n))
            g = tuple(
                tuple(v if x != 2 or y < 1 else 0 for x, v in enumerate(r))
                for y, r in enumerate(z)
            )
            return g, z

        q, t = pair(10)
        self.assertEqual(solve_task([pair(7), pair(8)], [q])[0][0], t)

    def test_noise(self):
        r = random.Random(192)
        for _ in range(15):

            def noise():
                return [[r.randrange(5) for _ in range(6)] for _ in range(5)]

            self.assertTrue(
                solve_task([(noise(), noise()) for _ in range(2)], [noise()])
            )
