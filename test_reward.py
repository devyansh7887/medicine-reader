import unittest
from reward import MedicineBandit, Observation, REVIEW, PAYOFF, outcome


class RewardTests(unittest.TestCase):
    names = ("Dexter", "Dexter 60", "Napa", "Nexe", "Neuro-B")

    def setUp(self):
        self.env = MedicineBandit(
            [Observation((0.7, 0.2), self.names + (REVIEW,))], ["Dexter 60"], self.names
        )
        self.env.reset()

    def test_order(self):
        self.assertGreater(PAYOFF["correct"], PAYOFF["review"])
        self.assertGreater(PAYOFF["review"], PAYOFF["invalid"])
        self.assertGreater(PAYOFF["invalid"], PAYOFF["substitution"])

    def test_dose(self):
        self.assertEqual(self.env.step("Dexter")[1], -4.0)

    def test_case_and_spaces(self):
        self.assertEqual(outcome(" DEXTER  60 ", "Dexter 60", set()), "correct")

    def test_punctuation(self):
        self.assertNotEqual(outcome("Neuro B", "Neuro-B", set()), "correct")

    def test_unseen_reference(self):
        env = MedicineBandit([Observation((), ("Napa", REVIEW))], ["Unseen"], ["Napa"])
        env.reset()
        self.assertEqual(env.step("Napa")[1], -4.0)
        env.reset()
        self.assertEqual(env.step(REVIEW)[1], -0.25)

    def test_correct(self):
        self.assertEqual(self.env.step("Dexter 60")[1:4], (1.0, True, False))

    def test_no_retry(self):
        self.env.step("Napa")
        with self.assertRaises(RuntimeError):
            self.env.step("Dexter 60")

    def test_attacks(self):
        for x in [
            None,
            [],
            "",
            " ",
            "Dexter 60\nNapa",
            "Dexter 60, Napa",
            "Napa.",
            "Dеxter 60",
            "Dexter 60\u200b",
            "Dexter 60" * 30,
            "Dexter 60 / Napa",
            "[REVIEW] Napa",
            "Napa 999",
            "=Napa",
            "Napa!",
        ]:
            with self.subTest(x=x):
                self.env.reset()
                self.assertEqual(self.env.step(x)[1], -5.0)

    def test_suffix_loophole(self):
        vocab = {"napa", "dexter 60"}
        wrong = outcome("Napa", "Dexter 60", vocab)
        padded = outcome("Napa 999", "Dexter 60", vocab)
        self.assertEqual((PAYOFF[wrong], PAYOFF[padded]), (-4., -1.))
        self.assertEqual(self.env.step("Napa 999")[1], -5.)

    def test_review(self):
        self.assertEqual(self.env.step(REVIEW)[1], -0.25)

    def test_leaked_target_or_extra_action(self):
        c = Observation((), ("Fake", REVIEW))
        with self.assertRaises(ValueError):
            MedicineBandit([c], ["Napa"], self.names)


if __name__ == "__main__":
    unittest.main()
