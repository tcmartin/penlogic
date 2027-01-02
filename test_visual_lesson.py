import base64, io, unittest
from pathlib import Path
import chat
import visual_lesson

try:
    import numpy
    from PIL import Image, ImageDraw
    from jepa_sensor import FILE
except ImportError:
    FILE = None


def photo(x):
    im = Image.new("RGB", (112, 112), "white")
    g = ImageDraw.Draw(im)
    g.rectangle((x, 30, x + 24, 68), fill=(100, 134, 160))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return dict(
        type="image_url",
        image_url=dict(
            url="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        ),
    )


def message(title, items):
    return dict(role="user", content=[dict(type="text", text=title), *items])


class Visual(unittest.TestCase):
    def test_missing(self):
        self.assertIn("labels", chat.respond([message("Classify images: A, B", [])])[0])
        self.assertIsNone(
            visual_lesson.handle([dict(type="text", text="Count shapes")])
        )

    @unittest.skipUnless(FILE, "NumPy and Pillow required")
    def test_offline_only(self):
        parts = [
            dict(type="image_url", image_url={"url": "https://example.com/image"})
        ] * 3
        self.assertIn(
            "inline", chat.respond([message("Classify images: A, B", parts)])[0]
        )

    @unittest.skipUnless(FILE, "NumPy and Pillow required")
    def test_spatial(self):
        parts = [photo(i) for i in (7, 9, 69, 71, 70)]
        m = message("Spatial images: lime, lime, berry, berry", parts)
        self.assertIn("berry", chat.respond([m])[0])

    @unittest.skipUnless(FILE, "NumPy and Pillow required")
    def test_ordinary(self):
        samples = [photo(7), photo(71), photo(8)]
        m = message("Classify images: lime, berry", samples)
        self.assertIn(
            "lime",
            chat.completion(dict(messages=[m]))["choices"][0]["message"]["content"],
        )

    @unittest.skipUnless(FILE and FILE.is_file(), "JEPA sensor required")
    def test_optional(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required")
        samples = [photo(7), photo(71), photo(71)]
        m = message("JEPA images: lime, berry", samples)
        self.assertIn(
            "berry",
            chat.completion(dict(messages=[m]))["choices"][0]["message"]["content"],
        )

        hybrid = message(
            "Hybrid images: lime, lime, berry, berry",
            [photo(i) for i in (7, 9, 69, 71, 70)],
        )
        answer = chat.respond([hybrid])[0]
        self.assertIn("berry", answer)
        self.assertIn("features", answer)

    @unittest.skipUnless(FILE, "NumPy required")
    def test_select_without_query(self):
        from hybrid_vision import classify_views

        rng = numpy.random.default_rng(389)
        labels = numpy.eye(2).repeat(4, axis=0)
        reps = {
            "example": numpy.vstack([labels, [[1, 0]]]),
            "noise": rng.normal(size=(9, 6)),
        }
        self.assertEqual(classify_views(reps, labels)[0], "example")
        reps["example"][-1] = [-90, 99]
        self.assertEqual(classify_views(reps, labels)[0], "example")
