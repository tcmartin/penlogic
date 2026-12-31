import unittest
from grade import math_equal, last_boxed, extract_gsm_answer, gsm_correct
from data_split import load


class TestGrade(unittest.TestCase):
    def test_dev_gold_self(self):
        for x in load("math500", "dev"):
            self.assertTrue(math_equal(x["answer"], x["answer"]), x["answer"])

    def test_variants(self):
        yes = [("\\frac{1}{2}", "0.5"), ("\\dfrac{3}{4}", "\\frac34"), ("x=3", "3"),
               ("2\\sqrt{3}", "\\sqrt{12}"), ("1,-2", "-2, 1"), ("(1,2)", "(1, 2)"),
               ("\\$18.90", "18.90"), ("90^\\circ", "90"), ("10\\%", "10"),
               ("\\text{(C)}", "C"), ("[2,5)", "[2, 5)"), ("\\pi/2", "\\frac{\\pi}{2}"),
               ("\\begin{pmatrix}1\\\\2\\end{pmatrix}", "\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}"),
               ("1000", "1,000"), ("5 \\text{ cm}", "5"), ("\\text{Evelyn}", "Evelyn"), ("[-2, 7]", "x \\in [-2,7]")]
        no = [("(1,2)", "(2,1)"), ("[2,5)", "(2,5)"), ("1,2", "1"), ("3", "4"),
              ("\\frac{1}{3}", "0.33"), ("x^2", "x^3")]
        for a, b in yes:
            self.assertTrue(math_equal(a, b), (a, b))
        for a, b in no:
            self.assertFalse(math_equal(a, b), (a, b))

    def test_boxed(self):
        self.assertEqual(last_boxed("so \\boxed{\\frac{1}{2}} done"), "\\frac{1}{2}")
        self.assertEqual(extract_gsm_answer("The answer is \\boxed{1,200}."), 1200)
        self.assertEqual(extract_gsm_answer("so 3 and then 18 dollars"), 18)
        self.assertTrue(gsm_correct(18.0, "18"))


if __name__ == "__main__":
    unittest.main()
