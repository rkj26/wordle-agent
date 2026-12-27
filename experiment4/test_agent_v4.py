import unittest

import torch as t
from torch.distributions import Categorical

if __package__:
    from .agent_v4 import Agent
    from .environment_v4 import Environment
    from .trainer_v4 import Trainer
else:
    from agent_v4 import Agent
    from environment_v4 import Environment
    from trainer_v4 import Trainer


class GRUActorTests(unittest.TestCase):
    def setUp(self):
        t.manual_seed(42)
        words = {"river", "tiger"}
        self.agent = Agent([Environment(words, seed=i) for i in range(2)])
        self.actor = self.agent.actor

    # EXPERIMENT 4 — A prefix changes later predictions, never its own probability table.
    def test_first_letter_conditions_the_second_distribution(self):
        obs = t.zeros(2, 417)
        actions = t.tensor([[16, 0, 0, 0, 0], [18, 0, 0, 0, 0]])
        probs = self.actor(obs, actions).softmax(dim=-1)
        t.testing.assert_close(probs[0, 0], probs[1, 0])
        self.assertFalse(t.allclose(probs[0, 1], probs[1, 1]))

    def test_teacher_forcing_never_reads_the_current_or_future_target(self):
        obs = t.zeros(2, 417)
        for i in range(5):
            actions = t.zeros(2, 5, dtype=t.long)
            actions[1, i:] = 1
            logits = self.actor(obs, actions)
            t.testing.assert_close(logits[0, :i + 1], logits[1, :i + 1])

    def test_greedy_decoding_matches_replay_and_starts_fresh(self):
        obs = t.randn(417)
        action, log_prob = self.actor.generate(obs, greedy=True)
        self.assertEqual(action.shape, (5,))
        self.assertEqual(log_prob.shape, ())
        logits = self.actor(obs, action)
        t.testing.assert_close(action, logits.argmax(dim=-1))
        self.actor.generate(t.randn(417), greedy=True)
        next_action, next_log_prob = self.actor.generate(obs, greedy=True)
        t.testing.assert_close(next_action, action)
        t.testing.assert_close(next_log_prob, log_prob)

    # EXPERIMENT 4 — Before the first update, every whole-guess PPO ratio should be one.
    def test_rollout_and_teacher_forcing_match_after_shuffling(self):
        self.agent.record_buffer(7)
        self.assertEqual(self.agent.buffer["actions"].shape, (14, 5))
        for batch in self.agent.get_minibatches(5):
            actions = batch["actions"]
            old_log_probs = batch["log_probs"]
            self.assertFalse(old_log_probs.requires_grad)
            logits = self.actor(batch["obs"], actions)
            self.assertEqual(logits.shape, (len(actions), 5, 26))
            letter_log_probs = Categorical(logits=logits).log_prob(actions)
            ratios = t.exp(letter_log_probs.sum(dim=-1) - old_log_probs)
            t.testing.assert_close(ratios, t.ones_like(ratios), atol=5e-6, rtol=0)

    def test_ppo_update_reaches_the_whole_actor(self):
        trainer = Trainer(
            self.agent, num_iterations=1, v_coeff=0.5, clip_coeff=0.2,
            e_coeff=0.002, timesteps=6, batch_size=12, ppo_epochs=1,
        )
        self.agent.record_buffer(6)
        batch = self.agent.get_minibatches(12)[0]
        objective = trainer.compute_objective(batch)
        objective.backward()
        for name, param in self.actor.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(t.isfinite(param.grad).all())
                self.assertGreater(param.grad.abs().sum().item(), 0)
        trainer.optimiser.step()
        self.assertTrue(t.isfinite(trainer.compute_objective(batch)))
