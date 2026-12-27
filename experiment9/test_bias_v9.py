import unittest

import torch as t
from torch.distributions import Categorical

from experiment8.agent_v8 import Actor as Baseline
from experiment9.agent_v9 import Actor, Agent, GREEN_BIASES
from experiment9.environment_v9 import Environment
from experiment9.trainer_v9 import Trainer
from feedback_probes.policies import checkpoint_path


class BiasTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment({"apple"}, seed=0)
        self.actor = Actor(green_bias=GREEN_BIASES["9b"])

    def test_only_previously_green_slots_change(self):
        empty = self.env.state.as_tensor()
        board, _, _ = self.env.guess("alley")
        obs = t.stack([empty, board.as_tensor()])
        expected = t.zeros(2, 5, 26)
        expected[1, 0, 0] = 3.0
        raw = self.actor.model(obs).unflatten(-1, (5, 26))
        t.testing.assert_close(self.actor(obs) - raw, expected)
        t.testing.assert_close(self.actor(obs[1]), raw[1] + expected[1])

    def test_green_bias_multiplies_odds_by_exp_three(self):
        self.env.guess("apxxx")
        obs = self.env.state.as_tensor()
        probs = self.actor(obs).softmax(-1)
        raw = self.actor.model(obs).unflatten(-1, (5, 26)).softmax(-1)
        factor = (probs[1, 15] / probs[1, 0]) / (raw[1, 15] / raw[1, 0])
        t.testing.assert_close(factor, t.tensor(3.0).exp())

    def test_disabling_bias_recovers_original_network(self):
        baseline = Baseline()
        baseline.load_state_dict(self.actor.state_dict())
        board, _, _ = self.env.guess("apxxx")
        self.actor.green_bias = GREEN_BIASES["9a"]
        t.testing.assert_close(self.actor(board.as_tensor()), baseline(board.as_tensor()))
        self.assertEqual(checkpoint_path("9b", 1000), checkpoint_path("9b_off", 1000))

    def test_rollout_and_ppo_use_same_logits(self):
        self.env.guess("apxxx")
        agent = Agent([self.env], green_bias=3)
        agent.record_buffer(6)
        trainer = Trainer(agent, 1000, 0.5, 0.2, 0, 6, 6)
        batch = agent.get_minibatches(6)[0]
        dist = Categorical(logits=agent.actor(batch["obs"]))
        t.testing.assert_close(dist.log_prob(batch["actions"]), batch["log_probs"])
        actual = trainer.compute_clipped_objective_and_entropy_bonus(batch)
        t.testing.assert_close(actual, batch["advantages"].sum(dim=-1).mean())
        self.assertEqual(trainer.scheduler.total_iters, 1000)
        self.assertEqual(trainer.eval_env.variant, "8b")
