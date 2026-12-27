import unittest

import torch

if __package__:
    from .environment_v6 import Environment
else:
    from environment_v6 import Environment


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment({"apple"}, auto_reset=False)

    def check_step(self, guess, expected, terminal=False):
        _, reward, done = self.env.guess(guess)
        torch.testing.assert_close(reward, torch.tensor(expected, dtype=torch.float32))
        self.assertEqual(done.item(), terminal)

    # EXPERIMENT 5 — Trace the proposed penalties on one complete game.
    def test_example_episode(self):
        self.check_step(torch.tensor([0, 23, 23, 23, 15]), 0.25)
        self.check_step("axxxp", -0.08)
        self.check_step("bxxxp", -0.13)
        self.check_step("apple", 1.75, terminal=True)

    def test_grey_cost_counts_every_occurrence_in_any_position(self):
        self.check_step("xxbbb", 0)
        self.check_step("ccxxx", -0.06)

    def test_only_a_repeat_in_the_same_yellow_slot_costs_points(self):
        self.check_step("lxxxx", 0.05)
        self.check_step("lbbbb", -0.02)
        self.check_step("clccc", 0)
        self.check_step("dddld", 0.15)

    def test_grey_duplicate_does_not_ban_the_letter(self):
        self.check_step("alley", 0.30)
        self.check_step("abblb", 0.15)

    def test_broken_green_overrides_grey(self):
        self.check_step("axxxx", 0.20)
        self.check_step("xbbbb", -0.05)

    def test_broken_green_overrides_prior_yellow(self):
        self.check_step("pxxxx", 0.05)
        self.check_step("abbbb", 0.20)
        self.check_step("pcccc", -0.05)

    def test_fifth_turn_charges_penalty_before_auto_reset(self):
        self.env = Environment({"apple"})
        self.check_step("zzzzz", 0)
        for _ in range(3):
            self.check_step("zzzzz", -0.10)
        self.check_step("zzzzz", -1.10, terminal=True)
        self.check_step("zzzzz", 0)

    def test_first_turn_win_is_unchanged(self):
        self.check_step("apple", 2, terminal=True)
