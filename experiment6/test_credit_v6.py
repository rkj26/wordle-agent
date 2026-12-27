import math
import unittest
from unittest.mock import patch

import torch as t
from torch.distributions import Categorical

if __package__:
    from .agent_v6 import Agent, OBS_SIZE
    from .environment_v6 import Environment
    from .trainer_v6 import Trainer
else:
    from agent_v6 import Agent, OBS_SIZE
    from environment_v6 import Environment
    from trainer_v6 import Trainer


# EXPERIMENT 6 — Check the local credit separately from shared future rewards.
class LetterCreditTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment({"apple"}, seed=0)

    def test_only_the_new_green_gets_discovery_credit(self):
        before = self.env.state.as_tensor()
        other = self.env.other_letter_rewards("axxxx")
        t.testing.assert_close(self.env.state.as_tensor(), before)
        self.assertEqual(self.env.history, [])
        _, reward, _ = self.env.guess("axxxx")
        t.testing.assert_close(reward - other, t.tensor([0.20, 0, 0, 0, 0]))

    def test_costs_follow_the_positions_that_incurred_them(self):
        self.env.guess("axxxx")
        other = self.env.other_letter_rewards("bxxxc")
        _, reward, _ = self.env.guess("bxxxc")
        t.testing.assert_close(reward - other, t.tensor([-0.05, -0.02, -0.02, -0.02, 0]))

    def test_either_l_can_supply_the_same_yellow(self):
        other = self.env.other_letter_rewards("alley")
        _, reward, _ = self.env.guess("alley")
        t.testing.assert_close(reward - other, t.tensor([0.20, 0, 0, 0.05, 0]))

    def test_baseline_ignores_its_own_letter(self):
        self.env.guess("axxxx")
        original = self.env.other_letter_rewards("apple")
        for i in range(5):
            changed = "apple"[:i] + "x" + "apple"[i + 1:]
            t.testing.assert_close(original[i], self.env.other_letter_rewards(changed)[i])

    def test_win_and_future_rewards_are_shared_until_reset(self):
        agent = Agent([self.env])
        axxxx = t.tensor([[0], [23], [23], [23], [23]])
        apple = t.tensor([[0], [15], [15], [11], [4]])
        with patch.object(t, "multinomial", side_effect=[axxxx, apple, apple]):
            _, _, returns, advantages, _ = agent.play_for_timesteps(self.env, 3)
        t.testing.assert_close(returns, t.tensor([2.0, 1.8, 2.0]))
        # The blank board's value is zero. All slots receive the next turn's 1.8.
        t.testing.assert_close(advantages[0], t.tensor([2.0, 1.8, 1.8, 1.8, 1.8]))
        t.testing.assert_close(advantages[2], t.full((5,), 1.2))

    def test_loss_is_shared_and_each_slot_pays_its_own_cost(self):
        agent = Agent([self.env])
        for _ in range(4):
            self.env.guess("zzzzz")
        with patch.object(t, "multinomial", return_value=t.full((5, 1), 25)):
            obs, _, returns, advantages, _ = agent.play_for_timesteps(self.env, 1)
        t.testing.assert_close(returns, t.tensor([-1.10]))
        t.testing.assert_close(advantages + agent.critic(obs)[:, None], t.full((1, 5), -1.02))

    def test_minibatch_preserves_five_ratios_and_one_return_per_board(self):
        agent = Agent([self.env, Environment({"alley"}, seed=1)])
        agent.record_buffer(3)
        for batch in agent.get_minibatches(4):
            size = len(batch["obs"])
            self.assertEqual(batch["returns"].shape, (size,))
            for key in ("actions", "advantages", "log_probs"):
                self.assertEqual(batch[key].shape, (size, 5))
            dist = Categorical(logits=agent.actor(batch["obs"]))
            t.testing.assert_close(batch["log_probs"], dist.log_prob(batch["actions"]))

    def test_clip_positive_and_negative_advantages_separately(self):
        trainer = Trainer(Agent([self.env]), 1, 0.5, 0.2, 0.0, 1, 1)
        ratios = t.tensor([[2.0, 0.5, 1.0, 1.0, 1.0]])
        batch = {
            "obs": t.zeros(1, OBS_SIZE),
            "actions": t.zeros(1, 5, dtype=t.long),
            "log_probs": -math.log(26) - ratios.log(),
            "advantages": t.tensor([[1.0, -1.0, 0.0, 0.0, 0.0]]),
        }
        objective = trainer.compute_clipped_objective_and_entropy_bonus(batch)
        t.testing.assert_close(objective, t.tensor(1.2 - 0.8))


if __name__ == "__main__":
    unittest.main()
