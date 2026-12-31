import json, unittest
from chat import respond
from boxes import Board
from reasoning import values
from chains import chooser


def ask(text):
    return respond([dict(role="user", content=text)])[0]


class Reasoning(unittest.TestCase):
    def test_give_up_point(self):
        b = Board(3, 3)
        s = sum(1 << i for i in (0, 2, 5, 8, 11, 13))
        e = chooser(b, values(), 3)(s, list(b.moves(s)))
        self.assertEqual((b.gain(s, e), b.value(s, e)), (0, 1))
        self.assertEqual((b.gain(s, 1 << 13), b.value(s, 1 << 13)), (1, -1))
        self.assertIn("edge 0.", ask('/boxes {"open":[0,2,5,8,11,13]}'))

    def test_grid(self):
        self.assertEqual(
            json.loads(
                ask(
                    '/grid {"examples":[[[[1,2]],[[2,1]]],[[[3,4]],[[4,3]]]],"query":[[6,7]]}'
                )
            )["prediction"],
            [[7, 6]],
        )

    def test_bounds(self):
        for text in [
            "/grid {}",
            '/grid {"examples":[[[],[]]]}',
            '/boxes {"open":[0,0]}',
            '/boxes {"size":[100,100],"open":[0]}',
        ]:
            self.assertIn("Invalid", ask(text))
