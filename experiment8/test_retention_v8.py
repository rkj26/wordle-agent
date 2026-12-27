import unittest
from unittest.mock import Mock, patch

import torch as t

from experiment8.main_v8 import Agent, Environment, Trainer
from feedback_probes.retention import measure


# EXPERIMENT 8 — Unless stated otherwise, APPLE is the answer and AP is known.
class RetentionTests(unittest.TestCase):
    def known_ap(self, variant):
        env = Environment({"apple"}, variant=variant)
        _, reward, _ = env.guess("apxxx")
        self.assertAlmostEqual(reward.item(), 0.40)
        return env

    def test_only_8b_rewards_retaining_prior_greens(self):
        for word, bonus in [("appbc", 0.10), ("abpcd", 0.05), ("bcpdf", 0.0)]:
            for variant in ("8a", "8b"):
                with self.subTest(word=word, variant=variant):
                    env = self.known_ap(variant)
                    _, reward, _ = env.guess(word)
                    expected = 0.20 + (bonus if variant == "8b" else 0)
                    self.assertAlmostEqual(reward.item(), expected)

    def test_no_discovery_means_no_bonus_even_for_a_different_guess(self):
        for variant in ("8a", "8b"):
            env = self.known_ap(variant)
            _, reward, _ = env.guess("apbcd")
            self.assertAlmostEqual(reward.item(), 0.0)
            _, reward, _ = env.guess("apbcd")
            self.assertAlmostEqual(reward.item(), -0.06)

    def test_repeating_four_greens_cannot_farm_reward(self):
        for variant in ("8a", "8b"):
            env = Environment({"apple"}, variant=variant)
            for expected in [0.80, -0.02, -0.02, -0.02, -1.02]:
                _, reward, _ = env.guess("apply")
                self.assertAlmostEqual(reward.item(), expected, places=6)
            self.assertEqual(env.state.t.item(), 0)

    def test_yellow_to_green_earns_only_the_increment(self):
        env = self.known_ap("8b")
        _, reward, _ = env.guess("aplbc")
        self.assertAlmostEqual(reward.item(), 1.5 * 0.05)
        _, reward, _ = env.guess("apdlf")
        self.assertAlmostEqual(reward.item(), 1.5 * (0.20 - 0.05))

    def test_clue_costs_apply_even_in_a_previously_green_slot(self):
        for variant in ("8a", "8b"):
            env = Environment({"apple"}, variant=variant)
            env.guess("plxxx")
            env.guess("apbcd")
            # P used to be yellow here. X is known absent. Both replace greens.
            self.assertEqual(env.position_costs("pxfff"), [0.02, 0.02, 0, 0, 0])

    def test_bonus_does_not_multiply_penalties_or_win(self):
        env = self.known_ap("8b")
        _, reward, _ = env.guess("appxx")
        self.assertAlmostEqual(reward.item(), 1.5 * 0.20 - 0.04)
        _, reward, done = env.guess("apple")
        self.assertTrue(done)
        self.assertAlmostEqual(reward.item(), 1.5 * 0.40 + 1, places=6)
        _, reward, _ = env.guess("apple")
        self.assertAlmostEqual(reward.item(), 2.0)

    def test_omitting_a_retained_slot_changes_the_bonus(self):
        env = self.known_ap("8b")
        before = env.state.as_tensor()
        other = env.other_letter_rewards("appbc")
        t.testing.assert_close(env.state.as_tensor(), before)
        self.assertEqual(len(env.history), 1)
        t.testing.assert_close(other, t.tensor([0.25, 0.25, 0, 0.30, 0.30]))
        _, reward, _ = env.guess("appbc")
        t.testing.assert_close(reward - other, t.tensor([0.05, 0.05, 0.30, 0, 0]))

    def test_omitted_letter_cannot_change_its_own_baseline(self):
        env = self.known_ap("8b")
        original = env.other_letter_rewards("apple")
        for i in range(5):
            changed = "apple"[:i] + "x" + "apple"[i + 1:]
            t.testing.assert_close(original[i], env.other_letter_rewards(changed)[i])

    def test_rollout_keeps_one_critic_target_and_five_actor_advantages(self):
        for variant, score in [("8a", 0.20), ("8b", 0.30)]:
            env = self.known_ap(variant)
            agent = Agent([env])
            action = t.tensor([[0], [15], [15], [1], [2]])  # APPBC
            with patch.object(t, "multinomial", return_value=action), patch.object(
                agent.critic, "forward", side_effect=[t.tensor(0.0), t.tensor(0.10)]
            ):
                _, _, returns, advantages, _ = agent.play_for_timesteps(env, 1)
            kept = 0.05 if variant == "8b" else 0
            t.testing.assert_close(returns, t.tensor([score + 0.10]))
            t.testing.assert_close(advantages, t.tensor([[kept, kept, score, 0, 0]]) + 0.10)

    def test_evaluation_uses_training_variant(self):
        for variant in ("8a", "8b"):
            agent = Agent([self.known_ap(variant)])
            trainer = Trainer(agent, 1, 0.5, 0.2, 0.002, 1, 1)
            self.assertEqual(trainer.eval_env.variant, variant)

    def test_probe_counts_repeats_as_retention_without_progress(self):
        env = Environment({"apple"}, auto_reset=False, variant="8b")
        guesses = ["apxxx", "appbc", "appbc", "apple"]
        logits = []
        for word in guesses:
            action = t.tensor([ord(letter) - ord("a") for letter in word])
            logits.append(t.nn.functional.one_hot(action, num_classes=26))
        counts = measure(Mock(side_effect=logits), env, ["apple"])
        self.assertEqual(counts["turns_with_known_green"], 3)
        self.assertEqual(counts["kept_at_least_one"], 3)
        self.assertEqual(counts["kept_and_discovered"], 2)
