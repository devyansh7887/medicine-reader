import tempfile
from pathlib import Path
import unittest
import numpy as np
from predict import lexicon
from reward import REVIEW
from model import decide, canonical, transform


class ReaderTests(unittest.TestCase):
    def test_lexicon(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "names"
            for s in [
                "\ufeffNapa\nDexter 60\n",
                "id,medicine_name\n1,Napa\n2,Dexter 60\n",
                "Text\nNapa\nDexter 60\n",
                "Drug Name\tID\nNapa\t1\nDexter 60\t2\n",
            ]:
                p.write_text(s, encoding="utf-8")
                self.assertEqual(lexicon(p), {"napa": "Napa", "dexter 60": "Dexter 60"})
            p.write_text("")
            with self.assertRaises(ValueError):
                lexicon(p)

    def test_centers(self):
        for n in (2700, 4608, 7308):
            x = np.ones((2, n), "f")
            self.assertTrue(np.isfinite(transform(x, x[0])).all())
            np.testing.assert_allclose(
                np.linalg.norm(transform(x, np.zeros(n)), axis=1), 1, atol=1e-5
            )

    def test_no_fallback_to_runner_up(self):
        names = np.array([["Dexter 60", "Dexter", "Napa"]])
        stats = np.array([[[1.0], [0.5], [0.1]]])
        p = dict(w1=np.ones((1, 1)), b1=0, w2=np.ones((1, 1)) * 8, b2=0, mu=0, sd=1)
        for mode in ["bandit", "threshold"]:
            self.assertEqual(
                decide(names, stats, p, canonical(["Dexter", "Napa"]), mode), [REVIEW]
            )
            self.assertEqual(
                decide(names, stats, p, canonical(["DEXTER 60"]), mode), ["DEXTER 60"]
            )
