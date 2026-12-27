import unittest
from unittest.mock import patch

import torch as t

from experiment7.main_v7 import Agent, Environment, Trainer
from feedback_probes.violations import same_board_retention


# EXPERIMENT 7 — Expected costs for the second through fifth guesses.
SCHEDULES = {
    "7a": [0.05, 0.10, 0.15, 0.20],
    "7b": [0.125, 0.125, 0.125, 0.125],
}


class ScheduleTests(unittest.TestCase):
    def test_every_turn_and_auto_reset(self):
        for variant, costs in SCHEDULES.items():
            env = Environment({"apple"}, variant=variant)
            for game in range(2):
                _, reward, _ = env.guess("axxxx")
                self.assertAlmostEqual(reward.item(), 0.20)
                for turn, cost in enumerate(costs, start=2):
                    with self.subTest(variant=variant, game=game, turn=turn):
                        # First X breaks green. The other four Xs are known grey.
                        _, reward, done = env.guess("xxxxx")
                        expected = -cost - 4 * 0.02
                        if turn == 5:
                            expected -= 1.0
                        self.assertAlmostEqual(reward.item(), expected, places=6)
                        self.assertEqual(done.item(), turn == 5)
                self.assertEqual(env.state.t.item(), 0)

    def test_multiple_greens_and_yellow_cost(self):
        for variant, costs in SCHEDULES.items():
            env = Environment({"apple"}, variant=variant)
            env.guess("apexx")
            self.assertEqual(env.position_costs("xxexx"),
                             [costs[0], costs[0], 0.02, 0.02, 0.02])

    def test_each_position_pays_only_its_own_immediate_cost(self):
        for variant, costs in SCHEDULES.items():
            env = Environment({"apple"}, variant=variant)
            env.guess("axxxx")
            for turn, cost in enumerate(costs, start=2):
                # B breaks the green, three Xs repeat greys, E discovers a green.
                before = env.state.as_tensor()
                other = env.other_letter_rewards("bxxxe")
                t.testing.assert_close(env.state.as_tensor(), before)
                full_score = 0.20 - cost - 3 * 0.02
                expected = t.tensor([-cost, -0.02, -0.02, -0.02, 0.20])
                t.testing.assert_close(full_score - other, expected)
                env.guess("axxxx")

    def test_gae_example_with_future_credit(self):
        env = Environment({"apple"})
        agent = Agent([env])
        # AXXXX earns 0.20. A rollout cut with V(next)=0.10 and V(now)=0 gives GAE=0.30.
        action = t.tensor([[0], [23], [23], [23], [23]])
        with patch.object(t, "multinomial", return_value=action), patch.object(
            agent.critic, "forward", side_effect=[t.tensor(0.0), t.tensor(0.10)]
        ):
            _, _, returns, advantages, _ = agent.play_for_timesteps(env, 1)
        t.testing.assert_close(returns, t.tensor([0.30]))
        t.testing.assert_close(advantages, t.tensor([[0.30, 0.10, 0.10, 0.10, 0.10]]))

    def test_terminal_loss_is_shared_after_subtraction(self):
        for variant, costs in SCHEDULES.items():
            env = Environment({"apple"}, variant=variant)
            agent = Agent([env])
            for _ in range(4):
                env.guess("axxxx")
            action = t.tensor([[1], [25], [25], [25], [25]])
            with patch.object(t, "multinomial", return_value=action):
                obs, _, returns, advantages, _ = agent.play_for_timesteps(env, 1)
            expected = t.tensor([[-1.0 - costs[-1], -1.0, -1.0, -1.0, -1.0]])
            t.testing.assert_close(advantages + agent.critic(obs)[:, None], expected)
            t.testing.assert_close(returns, t.tensor([-1.0 - costs[-1]]))

    def test_evaluation_uses_training_schedule(self):
        for variant in SCHEDULES:
            env = Environment({"apple"}, variant=variant)
            trainer = Trainer(Agent([env]), 1, 0.5, 0.2, 0.002, 1, 1)
            self.assertEqual(trainer.eval_env.variant, variant)

    def test_turn_probe_only_changes_normalized_time(self):
        env = Environment({"apple"})
        obs, _, _ = env.guess("axxxx")
        boards = obs.as_tensor().unsqueeze(0)
        original = boards.clone()
        seen = []

        def actor(inputs):
            seen.append(inputs.clone())
            return t.zeros(1, 5, 26)

        same_board_retention(actor, boards, obs.C.bool().unsqueeze(0))
        t.testing.assert_close(boards, original)
        self.assertEqual(len(seen), 4)
        for guesses_used, inputs in enumerate(seen, start=1):
            self.assertAlmostEqual(inputs[0, 0].item(), guesses_used / 5)
            t.testing.assert_close(inputs[:, 1:], original[:, 1:])


if __name__ == "__main__":
    unittest.main()
