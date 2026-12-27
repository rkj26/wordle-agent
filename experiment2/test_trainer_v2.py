import unittest
from contextlib import redirect_stdout
from io import StringIO
from math import log
from unittest.mock import patch

import torch as t

if __package__:
    from .agent_v2 import Agent
    from .environment_v2 import Environment
    from .trainer_v2 import Trainer
else:
    from agent_v2 import Agent
    from environment_v2 import Environment
    from trainer_v2 import Trainer


class TrainerTests(unittest.TestCase):
    def setUp(self):
        t.manual_seed(42)
        words = {"apple", "crane"}
        self.agent = Agent([Environment(words, seed=i) for i in range(2)])
        self.trainer = Trainer(
            self.agent,
            num_iterations=3,
            ppo_epochs=2,
            v_coeff=0.5,
            clip_coeff=0.2,
            e_coeff=0.002,
            timesteps=4,
            batch_size=3,
            eval_interval=2,
            eval_words=["apple", "crane"],
        )

    def test_one_rollout_per_iteration_and_one_update_per_minibatch(self):
        agent = self.agent
        trainer = self.trainer
        actor_before = agent.actor.model[-1].weight.detach().clone()
        critic_before = agent.critic.model[-1].weight.detach().clone()
        with (
            patch.object(agent, "record_buffer", wraps=agent.record_buffer) as collect,
            patch.object(agent, "get_minibatches", wraps=agent.get_minibatches) as shuffle,
            redirect_stdout(StringIO()),
        ):
            trainer.train()

        self.assertEqual(collect.call_count, 3)
        self.assertEqual(shuffle.call_count, 6)
        # Eight transitions split into batches of 3, 3 and 2 each epoch.
        for state in trainer.optimiser.state.values():
            self.assertEqual(state["step"].item(), 3 * 2 * 3)
        self.assertFalse(t.equal(actor_before, agent.actor.model[-1].weight))
        self.assertFalse(t.equal(critic_before, agent.critic.model[-1].weight))
        self.assertEqual(trainer.scheduler.last_epoch, 3)
        self.assertEqual(trainer.scheduler.get_last_lr(), [0.0])
        self.assertEqual([row["iteration"] for row in trainer.eval_history], [0, 2, 3])

    def test_clipping_is_elementwise_for_both_advantage_signs(self):
        self.trainer.e_coeff = 0
        uniform_log_prob = -5 * log(26)
        ratios = t.tensor([2.0, 0.625])
        minibatch = {
            "obs": t.zeros(2, 417),
            "actions": t.tensor([[0, 15, 15, 11, 4], [2, 17, 0, 13, 4]]),
            "log_probs": uniform_log_prob - ratios.log(),
            "advantages": t.tensor([1.0, -1.0]),
        }
        objective = self.trainer.compute_clipped_objective_and_entropy_bonus(minibatch)
        self.assertAlmostEqual(objective.item(), (1.2 - 0.8) / 2)

    def test_unchanged_policy_has_unit_ratio_for_each_guess(self):
        self.trainer.e_coeff = 0
        self.agent.record_buffer(4)
        for minibatch in self.agent.get_minibatches(5):
            minibatch["advantages"] = t.ones_like(minibatch["advantages"])
            objective = self.trainer.compute_clipped_objective_and_entropy_bonus(minibatch)
            t.testing.assert_close(objective, t.tensor(1.0))

    def test_entropy_bonus_sums_positions_and_averages_guesses(self):
        minibatch = {
            "obs": t.zeros(2, 417),
            "actions": t.zeros(2, 5, dtype=t.long),
            "log_probs": t.full((2,), -5 * log(26)),
            "advantages": t.zeros(2),
        }
        objective = self.trainer.compute_clipped_objective_and_entropy_bonus(minibatch)
        self.assertAlmostEqual(objective.item(), self.trainer.e_coeff * 5 * log(26))

    def test_greedy_evaluation_keeps_training_state_and_shows_terminal_guess(self):
        agent = self.agent
        agent.record_buffer(3)
        rng = agent.rng.get_state()
        boards = [env.state.as_tensor() for env in agent.envs]
        answers = [env.correct_word for env in agent.envs]
        buffer = {key: value.clone() for key, value in agent.buffer.items() if key != "size"}

        with t.no_grad():
            output = agent.actor.model[-1]
            output.weight.zero_()
            biases = output.bias.view(5, 26)
            biases[t.arange(5), [0, 15, 15, 11, 4]] = 1.0
        with redirect_stdout(StringIO()) as output:
            metrics = self.trainer.evaluate(display=True)
        self.assertIn("🟩 🟩 🟩 🟩 🟩", output.getvalue())
        self.assertEqual(metrics["win_rate"], 0.5)
        self.assertEqual(metrics["avg_reward"], 0.625)
        self.assertEqual(metrics["avg_guesses_on_wins"], 1)
        self.assertEqual(metrics["avg_greens"], 3.0)
        self.assertEqual(metrics["avg_unresolved"], 0.5)
        self.assertEqual(metrics["vocabulary_rate"], 1.0)
        self.assertEqual(metrics["repeat_rate"], 4 / 6)
        self.assertEqual(metrics["wins_by_turn"], {1: 1, 2: 0, 3: 0, 4: 0, 5: 0})
        self.assertEqual(len(self.trainer.eval_env.history), 5)
        self.assertEqual(metrics, self.trainer.evaluate())
        self.assertTrue(agent.actor.training)
        self.assertTrue(t.equal(rng, agent.rng.get_state()))
        for i, env in enumerate(agent.envs):
            self.assertEqual(env.correct_word, answers[i])
            t.testing.assert_close(env.state.as_tensor(), boards[i])
        for key, value in buffer.items():
            t.testing.assert_close(agent.buffer[key], value)

    def test_no_wins_has_no_average_winning_turn(self):
        self.trainer.eval_words = ("crane",)
        with t.no_grad():
            self.agent.actor.model[-1].weight.zero_()
        metrics = self.trainer.evaluate()
        self.assertIsNone(metrics["avg_guesses_on_wins"])
        self.assertAlmostEqual(metrics["avg_reward"], -0.8)
        self.assertEqual(metrics["vocabulary_rate"], 0.0)
        self.assertEqual(metrics["repeat_rate"], 4 / 5)
