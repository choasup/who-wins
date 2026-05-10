import unittest

from who_wins.wallet import Wallet


class TestWallet(unittest.TestCase):
    def test_signup_grants_initial_balance(self):
        w = Wallet()
        w.signup("alice")
        self.assertEqual(w.balance("alice"), 1000)

    def test_double_signup_rejected(self):
        w = Wallet()
        w.signup("alice")
        with self.assertRaises(ValueError):
            w.signup("alice")

    def test_entry_fee_then_payout(self):
        w = Wallet()
        w.signup("alice")
        w.signup("bob")
        w.transfer("alice", -100, "entry_fee")
        w.transfer("bob", -100, "entry_fee")
        # bob wins the 200-token pot
        w.transfer("bob", +200, "prize_payout")
        self.assertEqual(w.balance("alice"), 900)
        self.assertEqual(w.balance("bob"), 1100)

    def test_overdraft_rejected(self):
        w = Wallet()
        w.signup("alice")
        with self.assertRaises(ValueError):
            w.transfer("alice", -2000, "entry_fee")

    def test_unknown_kind_rejected(self):
        w = Wallet()
        w.signup("alice")
        with self.assertRaises(ValueError):
            w.transfer("alice", -10, "bogus_kind")


if __name__ == "__main__":
    unittest.main()
