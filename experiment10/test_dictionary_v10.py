import unittest
from unittest.mock import Mock, patch

import torch as t
from torch.distributions import Categorical

from experiment9.agent_v9 import Actor as LetterActor
from feedback_probes.dictionary import word_marginals
from feedback_probes.policies import LONG_RUN, checkpoint_path, load_actor
from feedback_probes.stalls import measure as measure_stalls
from .agent_v10 import Actor, Agent
from .environment_v10 import Environment
from .main_v10 import load_vocabulary
from .trainer_v10 import Trainer
from . import main_v10


class DictionaryTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment({"apple", "alley", "smile"}, seed=0, answers={"apple"})

    def test_actions_include_held_out_guesses_and_no_other_strings(self):
        before = self.env.state.as_tensor()
        for invalid in ("zzzzz", t.tensor([25] * 5), t.tensor(-1), t.tensor(3)):
            with self.assertRaises((ValueError, IndexError)):
                self.env.guess(invalid)
        t.testing.assert_close(before, self.env.state.as_tensor())
        self.assertEqual(self.env.history, [])
        self.env.guess(t.tensor(self.env.words.index("smile")))
        self.assertEqual(self.env.history[0][0], "smile")
        self.assertEqual(self.env.correct_word, "apple")

    def test_one_word_index_cannot_name_two_different_words(self):
        with self.assertRaises(ValueError):
            Agent([self.env, Environment({"carer"})])

    def test_main_defaults_to_1000_iterations_without_running_training(self):
        with patch.object(main_v10, "Trainer") as trainer:
            main_v10.main()
        self.assertEqual(trainer.call_args.kwargs["num_iterations"], 1000)
        self.assertEqual(trainer.call_args.kwargs["agent"].actor.green_bias, 3.0)
        trainer.return_value.train.assert_called_once()

    def test_short_schedule_remains_available(self):
        with patch.object(main_v10, "Trainer") as trainer:
            main_v10.main(num_iterations=100)
        self.assertEqual(trainer.call_args.kwargs["num_iterations"], 100)
        self.assertNotEqual(checkpoint_path("10", 100), checkpoint_path(LONG_RUN, 100))

    def test_long_run_and_dictionary_control_load_the_intended_weights(self):
        params = Actor(self.env.words).state_dict()
        for mode, source, step in [("10", "10", 100), (LONG_RUN, LONG_RUN, 1000),
                                  ("9b_dict", "9b", 1000)]:
            with self.subTest(mode=mode), patch("torch.load", return_value=params) as loader:
                actor = load_actor(mode)
                self.assertEqual(loader.call_args.args[0].name, f"actor_v{source}_{step}.pt")
                self.assertIsInstance(actor, Actor)
                self.assertEqual(actor.green_bias, 3.0)

    def test_word_probabilities_equal_conditioned_letter_probabilities(self):
        actor = Actor(self.env.words)
        letters = LetterActor(green_bias=3)
        letters.load_state_dict(actor.state_dict())
        empty = self.env.state.as_tensor()
        board, _, _ = self.env.guess("alley")
        obs = t.stack((empty, board.as_tensor()))
        letter_probs = letters(obs).softmax(-1)
        weights = []
        for word in self.env.words:
            probability = t.ones(2)
            for i, c in enumerate(word):
                probability *= letter_probs[:, i, ord(c) - ord("a")]
            weights.append(probability)
        expected = t.stack(weights, dim=1)
        expected = expected / expected.sum(dim=-1, keepdim=True)
        t.testing.assert_close(actor(obs).softmax(-1), expected)
        t.testing.assert_close(actor(obs[1]), actor(obs)[1])

    def test_probe_counts_words_with_repeated_letters_once(self):
        words = ("apple", "alley", "queen", "qatar")
        actor = Actor(words)
        # Zero input and zero linear biases give uniform probability over words.
        probs, anywhere, _, u_after_q = word_marginals(actor, t.zeros(1, 417))
        t.testing.assert_close(probs[0, :, 0], t.tensor([0.5, 0.25, 0, 0.25, 0]))
        self.assertAlmostEqual(anywhere[0, 0].item(), 0.75)
        self.assertAlmostEqual(u_after_q[0].item(), 0.5)

    def test_ppo_uses_one_ratio_and_one_entropy_per_word(self):
        agent = Agent([self.env])
        trainer = Trainer(agent, 100, 0.5, 0.2, 0.002, 8, 8, eval_words=["smile"])
        agent.record_buffer(8)
        batch = agent.get_minibatches(8)[0]
        for key in ("actions", "log_probs", "advantages", "returns"):
            self.assertEqual(batch[key].shape, (8,))
        policy = Categorical(logits=agent.actor(batch["obs"]))
        t.testing.assert_close(policy.log_prob(batch["actions"]), batch["log_probs"])
        expected = batch["advantages"].mean() + 0.002 * policy.entropy().mean()
        t.testing.assert_close(trainer.compute_clipped_objective_and_entropy_bonus(batch), expected)
        trainer.compute_objective(batch).backward()
        for param in agent.actor.parameters():
            self.assertTrue(t.isfinite(param.grad).all())
        self.assertIsInstance(trainer.eval_env, Environment)
        self.assertEqual(trainer.evaluate()["vocabulary_rate"], 1)

    def test_full_dictionary_sampling_and_greedy_evaluation(self):
        vocabulary, training, held_out = load_vocabulary()
        env = Environment(vocabulary, seed=42, answers=training)
        self.assertEqual(len(env.words), 8507)
        self.assertTrue(set(held_out).isdisjoint(env.answers))
        agent = Agent([env])
        trainer = Trainer(agent, 100, 0.5, 0.2, 0.002, 4, 4, eval_words=held_out[:4])
        agent.record_buffer(4)
        for action in agent.buffer["actions"]:
            self.assertIn(env.decode_action(action), vocabulary)
        self.assertEqual(trainer.evaluate()["vocabulary_rate"], 1)

    def test_four_green_probe_counts_games_and_ignores_last_turn_discovery(self):
        env = Environment({"apple", "apply", "berry"}, auto_reset=False)
        games = [
            ["apply", "apply", "apply", "apply", "apply"],
            ["berry", "berry", "berry", "berry", "apply"],
            ["apply", "apple"],
        ]
        scores = []
        for game in games:
            for word in game:
                scores.append(t.eye(len(env.words))[env.words.index(word)])
        counts = measure_stalls(Mock(side_effect=scores), env, ["apple"] * 3)
        self.assertEqual(counts["games_with_repeat"], 2)
        self.assertEqual(counts["games_with_four_before_guess"], 2)
        self.assertEqual(counts["games_repeating_after_four"], 1)
        self.assertEqual(counts["wins_after_four"], 1)
