import unittest

from who_wins.agents.baseline import AlwaysCooperate, AlwaysDefect, TitForTat
from who_wins.tournament import run_round_robin
from who_wins.types import RuleSpec


class TestTournament(unittest.TestCase):
    def test_round_robin_match_count(self):
        rules = RuleSpec(continuation_prob=1.0, max_rounds=5)
        agents = [AlwaysCooperate(), AlwaysDefect(), TitForTat()]
        result = run_round_robin(agents, rules, seed=42)
        self.assertEqual(len(result.matches), 3)
        self.assertEqual(len(result.leaderboard), 3)
        self.assertEqual(sum(s for _, s in result.leaderboard),
                         sum(m.score_a + m.score_b for m in result.matches))

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            run_round_robin([AlwaysCooperate(), AlwaysCooperate()], RuleSpec())

    def test_deterministic_with_seed(self):
        rules = RuleSpec(continuation_prob=0.95, max_rounds=200)
        agents1 = [AlwaysCooperate(), AlwaysDefect(), TitForTat()]
        agents2 = [AlwaysCooperate(), AlwaysDefect(), TitForTat()]
        r1 = run_round_robin(agents1, rules, seed=7)
        r2 = run_round_robin(agents2, rules, seed=7)
        self.assertEqual(r1.leaderboard, r2.leaderboard)

    def test_match_rounds_forces_equal_length(self):
        # With geometric termination + low δ matches end at random rounds; the
        # match_rounds override pins every pair to exactly N rounds.
        rules = RuleSpec(continuation_prob=0.5, max_rounds=10)
        agents = [AlwaysCooperate(), AlwaysDefect(), TitForTat()]
        result = run_round_robin(agents, rules, seed=42, match_rounds=50)
        for m in result.matches:
            self.assertEqual(m.rounds, 50)


if __name__ == "__main__":
    unittest.main()
