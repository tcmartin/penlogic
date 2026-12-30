import unittest
from reason import story
from grids import solve_task


class GeneralizationTests(unittest.TestCase):
    def test_pronoun(self):
        self.assertEqual(
            story(
                "Luca and Noor ran to the station. Then they walked to the market. Where is Noor?"
            ),
            "market",
        )

    def test_history(self):
        self.assertEqual(
            story(
                "This evening Ada went to the pier. Yesterday Ada went to the station. This morning Ada went to the farm. Where was Ada before the pier?"
            ),
            "farm",
        )

    def test_object(self):
        self.assertEqual(
            story(
                "Nora moved to the cafe. Nora got the ring. Nora handed the ring to Luka. Luka ran to the library. Where is the ring?"
            ),
            "library",
        )

    def test_fronted(self):
        self.assertEqual(
            story("To the pier, Noor and Luka ran. Where is Luka?"), "pier"
        )

    def test_reflection(self):
        pairs = [([[1, 0, 2]], [[2, 0, 1]]), ([[1, 1, 0]], [[0, 1, 1]])]
        self.assertEqual(solve_task(pairs, [[[5, 3, 6]]])[0][0], ((6, 3, 5),))

    def test_scale(self):
        pairs = [([[1, 2]], [[1, 1, 2, 2], [1, 1, 2, 2]])]
        self.assertEqual(
            solve_task(pairs, [[[3, 4]]])[0][0], ((3, 3, 4, 4), (3, 3, 4, 4))
        )
