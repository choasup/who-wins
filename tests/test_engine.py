import unittest

from who_wins.agents.baseline import (
    AlwaysCooperate,
    AlwaysDefect,
    Grudger,
    Pavlov,
    TitForTat,
    TitForTwoTats,
)
from who_wins.engine import run_match
from who_wins.types import Action, RuleSpec


class TestPayoff(unittest.TestCase):
    def test_payoff_matrix(self):
        r = RuleSpec()
        self.assertEqual(r.payoff(Action.C, Action.C), 3)
        self.assertEqual(r.payoff(Action.C, Action.D), 0)
        self.assertEqual(r.payoff(Action.D, Action.C), 5)
        self.assertEqual(r.payoff(Action.D, Action.D), 1)


class TestMatch(unittest.TestCase):
    def setUp(self):
        # Deterministic 10-round matches, no early termination, no noise.
        self.rules = RuleSpec(continuation_prob=1.0, max_rounds=10)

    def test_mutual_cooperation(self):
        m = run_match(AlwaysCooperate(), AlwaysCooperate(), self.rules, seed=1)
        self.assertEqual(m.rounds, 10)
        self.assertEqual(m.score_a, 30)
        self.assertEqual(m.score_b, 30)

    def test_defector_beats_cooperator(self):
        m = run_match(AlwaysDefect(), AlwaysCooperate(), self.rules, seed=1)
        self.assertEqual(m.score_a, 50)
        self.assertEqual(m.score_b, 0)

    def test_tft_mirrors_defect(self):
        rules = RuleSpec(continuation_prob=1.0, max_rounds=5)
        m = run_match(TitForTat(), AlwaysDefect(), rules, seed=1)
        # r0 (C,D) -> 0,5  ;  r1..r4 (D,D) -> 1,1 each
        self.assertEqual(m.score_a, 0 + 4 * 1)
        self.assertEqual(m.score_b, 5 + 4 * 1)

    def test_tft_vs_tft_cooperates_forever(self):
        m = run_match(TitForTat(), TitForTat(), self.rules, seed=1)
        self.assertEqual(m.score_a, 30)
        self.assertEqual(m.score_b, 30)
        for a, b in m.log:
            self.assertEqual((a, b), (Action.C, Action.C))

    def test_tit_for_two_tats_forgives_one_defection(self):
        rules = RuleSpec(continuation_prob=1.0, max_rounds=4)
        # Opponent: D, C, D, C  -> never two D's in a row, TT2T should always C.
        class Pattern:
            name = "pattern"
            seq = [Action.D, Action.C, Action.D, Action.C]
            def setup(self, _): self.i = 0
            def act(self, obs):
                a = self.seq[self.i]
                self.i += 1
                return a
        m = run_match(TitForTwoTats(), Pattern(), rules, seed=1)
        for a, _ in m.log:
            self.assertEqual(a, Action.C)

    def test_grudger_resets_per_match(self):
        g = Grudger()
        rules = RuleSpec(continuation_prob=1.0, max_rounds=3)
        # Match 1: vs AD, grudger gets angry forever.
        m1 = run_match(g, AlwaysDefect(), rules, seed=1)
        self.assertGreater(m1.score_a, 0)  # at least D-D rounds give 1 each
        # Match 2: vs AC, grudger should not still be angry from match 1.
        m2 = run_match(g, AlwaysCooperate(), rules, seed=1)
        for a, _ in m2.log:
            self.assertEqual(a, Action.C)

    def test_pavlov_first_move_cooperates(self):
        rules = RuleSpec(continuation_prob=1.0, max_rounds=1)
        m = run_match(Pavlov(), AlwaysCooperate(), rules, seed=1)
        self.assertEqual(m.log[0][0], Action.C)

    def test_match_terminates_at_max_rounds_when_delta_one(self):
        rules = RuleSpec(continuation_prob=1.0, max_rounds=7)
        m = run_match(AlwaysCooperate(), AlwaysCooperate(), rules, seed=1)
        self.assertEqual(m.rounds, 7)


if __name__ == "__main__":
    unittest.main()
