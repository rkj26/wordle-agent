import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch as t
from torch.distributions import Categorical

from experiment10.environment_v10 import Environment
from feedback_probes.train_10k import resume, save_state, update
from .agent_v11 import Agent, masked_logits
from .trainer_v11 import Trainer


# EXPERIMENT 11 — Check masks across time, episode resets and PPO updates.
class TrainingNoRepeatTests(unittest.TestCase):
    def setUp(self):
        t.set_num_threads(1)
        t.manual_seed(42)
        words = {"alley", "braky", "braxy", "crain", "stale", "stone"}
        self.env = Environment(words, seed=0, answers={"stone"})
        self.agent = Agent([self.env])
        self.trainer = Trainer(self.agent, num_iterations=1000, ppo_epochs=2,
                               timesteps=8, batch_size=3, v_coeff=.5,
                               clip_coeff=.2, e_coeff=.002, eval_words=["stone"])

    def test_batched_mask_and_gradients(self):
        logits = t.randn(2, 6, requires_grad=True)
        history = t.tensor([[0, 2, -1, -1], [1, 4, 3, -1]])
        masked = masked_logits(logits, history)
        dist = Categorical(logits=masked)
        self.assertTrue(t.isfinite(logits).all())
        self.assertEqual(dist.probs[0, 0].item(), 0)
        self.assertEqual(dist.probs[1, 4].item(), 0)
        t.testing.assert_close(dist.probs.sum(-1), t.ones(2))
        (dist.entropy().mean() + dist.log_prob(t.tensor([1, 0])).mean()).backward()
        self.assertTrue(t.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[0, 2].item(), 0)

    def test_rollouts_and_shuffled_minibatches_match_old_probabilities(self):
        self.agent.record_buffer(17)
        self.agent.record_buffer(17)  # The second rollout can start mid-game.
        count = 0
        for batch in self.agent.get_minibatches(4):
            history = batch["previous_actions"]
            self.assertFalse((history == batch["actions"].unsqueeze(-1)).any())
            logits = masked_logits(self.agent.actor(batch["obs"]), history)
            new = Categorical(logits=logits).log_prob(batch["actions"])
            t.testing.assert_close(new, batch["log_probs"], atol=2e-6, rtol=1e-5)
            count += len(new)
        self.assertEqual(count, 17)

    def test_early_wins_clear_history(self):
        answer = self.agent.word_indices["stone"]
        with patch("torch.multinomial", return_value=t.tensor([answer])):
            rollout = self.agent.play_for_timesteps(self.env, 3)
        self.assertTrue((rollout[-1] == -1).all())
        self.assertEqual(self.env.history, [])

    def test_five_turn_losses_clear_history(self):
        indices = [i for word, i in self.agent.word_indices.items() if word != "stone"]
        draws = [t.tensor([i]) for i in indices + indices[:1]]
        with patch("torch.multinomial", side_effect=draws):
            rollout = self.agent.play_for_timesteps(self.env, 6)
        self.assertEqual((rollout[-1][4] >= 0).sum().item(), 4)
        self.assertTrue((rollout[-1][5] == -1).all())

    def test_update_and_resume_preserve_history_and_rng(self):
        before = self.agent.actor.model[0].weight.detach().clone()
        update(self.trainer)
        self.assertFalse(t.equal(before, self.agent.actor.model[0].weight))
        self.assertTrue(all(t.isfinite(p).all() for p in self.agent.actor.parameters()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "resume.pt"
            save_state(self.trainer, 1, path)
            expected = self.agent.play_for_timesteps(self.env, 8)
            self.assertEqual(resume(self.trainer, path), 1)
            actual = self.agent.play_for_timesteps(self.env, 8)
            for a, b in zip(actual, expected):
                t.testing.assert_close(a, b, rtol=0, atol=0)
# END EXPERIMENT 11


if __name__ == "__main__":
    unittest.main()
